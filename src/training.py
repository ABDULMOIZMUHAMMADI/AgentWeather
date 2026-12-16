"""Day 4: training pipeline.

How to run:
    python src/training.py                     # data from Hopsworks, models into the Model Registry
    python src/training.py --csv eda_output/data_snapshot.csv --no-registry   # test without Hopsworks
    python src/training.py --skip-lstm --skip-sarimax                         # quick test (Ridge/RF only)

What it does:
  1. Load features + targets from the Feature Store (the newest 24 rows have no target; they are only for forecasting)
  2. TIME-BASED split: last 14 days = validation, everything before = train (with a 24-hour gap in between,
     so train targets do not reach into the validation period)
  3. 5 models per target: naive baseline (value from 24 hours ago), Ridge, Random Forest,
     SARIMAX, LSTM. Metrics: RMSE, MAE, R2
  4. Pick the best model per target (naive excluded) and refit it on train + validation
  5. Model Registry: replace the old model only if the new one is better on validation
     ("better" = skill against the naive baseline, because the validation window moves every day)
  6. SHAP (on the Random Forest) for every target
"""
import argparse
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import modeling as M

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
FAMILIES = ["naive", "ridge", "rf", "sarimax", "lstm"]


def load_data(csv):
    if csv:
        df = pd.read_csv(csv)
        project = None
    else:
        import hopsworks
        from dotenv import load_dotenv
        from utils import get_fg
        load_dotenv()
        project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
        df = get_fg(project.get_feature_store()).read()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df, project


def clean(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def register_if_better(mr, name, folder, meta):
    """Hopsworks Model Registry: a new model is saved only if its skill is better."""
    model_name = f"weather_{name}"
    try:
        best = mr.get_best_model(model_name, "skill", "min")
        old = (best.training_metrics or {}).get("skill")
    except Exception:
        best, old = None, None  # there was no model before
    new = meta["skill"]
    if old is not None and not (new < old):
        return "kept_old", f"new skill {new:.3f} >= old {old:.3f}"
    metrics = {k: clean(v) for k, v in dict(
        score=meta["score"], rmse=meta["metrics"]["rmse"], mae=meta["metrics"]["mae"],
        r2=meta["metrics"].get("r2"), skill=meta["skill"], naive_rmse=meta["naive_rmse"]).items()}
    metrics = {k: v for k, v in metrics.items() if v is not None}
    m = mr.python.create_model(name=model_name, metrics=metrics,
                               description=f"24h-ahead {name} forecast ({meta['family']}), "
                                           f"trained until {meta['trained_until']}")
    m.save(str(folder), keep_original_files=True)
    return "registered", f"skill {new:.3f}" + (f" (old {old:.3f})" if old is not None else " (first model)")


def shap_step(rf_models, df, val, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap
    X = df.iloc[val][M.FEATURES]
    if len(X) > 300:
        X = X.sample(300, random_state=0)
    rows = []
    for name, pred in rf_models.items():
        imps = []
        for k, model in pred.models.items():
            sv = shap.TreeExplainer(model).shap_values(X)
            imps.append(np.abs(sv).mean(0))
            if k in ("y", "sin"):
                plt.figure()
                shap.summary_plot(sv, X, show=False, max_display=15)
                plt.title(f"SHAP: {name} (Random Forest)")
                plt.tight_layout()
                plt.savefig(out_dir / f"shap_{name}.png", dpi=120, bbox_inches="tight")
                plt.close()
        for f, v in zip(M.FEATURES, np.mean(imps, 0)):
            rows.append(dict(target=name, feature=f, mean_abs_shap=float(v)))
    pd.DataFrame(rows).to_csv(out_dir / "shap_importance.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="read data from a CSV instead of Hopsworks (for tests)")
    ap.add_argument("--out-dir", default=str(ROOT / "training_output"))
    ap.add_argument("--val-days", type=int, default=14)
    ap.add_argument("--skip-lstm", action="store_true")
    ap.add_argument("--skip-sarimax", action="store_true")
    ap.add_argument("--no-refit", action="store_true", help="do not refit the winner on train+val")
    ap.add_argument("--no-registry", action="store_true")
    ap.add_argument("--no-shap", action="store_true")
    a = ap.parse_args()

    out = Path(a.out_dir)
    (out / "models").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    df, project = load_data(a.csv)
    df = M.prepare(df)
    labeled = np.where(df["target_aqi"].notna().values)[0]
    val_n = min(a.val_days * 24, len(labeled) // 4)
    val = labeled[-val_n:]
    train = labeled[: -val_n - M.HORIZON]
    if len(train) < 24 * 7:
        sys.exit(f"Not enough training data ({len(train)} rows). At least 7 days are needed.")
    ts = df["timestamp"]
    print(f"Rows: {len(df)} | labeled: {len(labeled)} | forecast-only (no target): {len(df) - len(labeled)}")
    print(f"Train: {len(train)} rows ({ts[train[0]]:%d %b} -> {ts[train[-1]]:%d %b}) | "
          f"Validation: {len(val)} rows ({ts[val[0]]:%d %b} -> {ts[val[-1]]:%d %b})\n")

    y_val = {n: df[c["target"]].values[val] for n, c in M.TARGETS.items()}
    preds, fitted, rows = {}, {}, []   # preds[(name, fam)] = validation predictions

    def record(name, fam, p, secs):
        m = M.evaluate(name, y_val[name], p)
        preds[(name, fam)] = p
        rows.append(dict(target=name, family=fam, seconds=round(secs, 1), **m))
        print(f"  {name:11s} {fam:8s} RMSE={m['rmse']:9.4f}  MAE={m['mae']:9.4f}  R2={m.get('r2', float('nan')):7.3f}"
              f"  ({secs:.0f}s)")

    # ---------- 1) naive, Ridge, Random Forest, SARIMAX (one per target)
    for name, cfg in M.TARGETS.items():
        t = time.time(); p = M.fit_naive(name)
        record(name, "naive", p.predict(df, val), time.time() - t); fitted[(name, "naive")] = p
        for fam, fn in (("ridge", M.fit_ridge), ("rf", M.fit_rf)):
            t = time.time(); p = fn(df, train, name)
            record(name, fam, p.predict(df, val), time.time() - t); fitted[(name, fam)] = p
        if cfg["sarimax"] and not a.skip_sarimax:
            t = time.time()
            try:
                p = M.fit_sarimax(df, name, int(train[-1]))
                record(name, "sarimax", p.predict(df, val), time.time() - t); fitted[(name, "sarimax")] = p
            except Exception as e:
                print(f"  {name:11s} sarimax  FAILED: {e}")

    # ---------- 2) LSTM (one model, all targets)
    lstm_epochs = None
    if not a.skip_lstm:
        try:
            t = time.time(); shared = M.fit_lstm(df, train); secs = time.time() - t
            lstm_epochs = shared.best_epochs
            allp = shared.predict_all(df, val)
            for name in M.TARGETS:
                record(name, "lstm", allp[name], secs / len(M.TARGETS))
                fitted[(name, "lstm")] = M.LstmPredictor(name, shared)
            print(f"  (LSTM best epoch: {lstm_epochs})")
        except Exception as e:  # if TensorFlow / DLL is broken, the other models still run
            print(f"  LSTM skip: {type(e).__name__}: {str(e)[:150]}")
            print("  (pip install tensorflow  | needs Python 3.11. Or skip this step with --skip-lstm.)")

    res = pd.DataFrame(rows)
    naive = res[res.family == "naive"].set_index("target")["rmse"]
    res["skill"] = res.apply(lambda r: r.rmse / naive[r.target] if naive[r.target] > 0 else np.nan, axis=1)
    res.to_csv(out / "results.csv", index=False)

    # ---------- 3) best model per target (naive excluded)
    best_rows, final = [], {}
    all_labeled = labeled
    need_lstm_refit = False
    for name in M.TARGETS:
        cand = res[(res.target == name) & (res.family != "naive")].sort_values("rmse")
        b = cand.iloc[0]
        best_rows.append(dict(target=name, best_family=b.family, rmse=b.rmse, mae=b.mae, r2=b.r2,
                              naive_rmse=naive[name], skill=b.skill, beats_naive=bool(b.skill < 1)))
    best = pd.DataFrame(best_rows)
    if (best.best_family == "lstm").any() and not a.no_refit:
        need_lstm_refit = True

    shared_final = None
    if need_lstm_refit:
        print("\nRefitting the LSTM on train+validation ...")
        shared_final = M.fit_lstm(df, all_labeled, epochs=max(lstm_epochs or 20, 5))

    print("\nRefit + save ...")
    trained_until = str(ts[labeled[-1]])
    for _, b in best.iterrows():
        name, fam = b.target, b.best_family
        pred = fitted[(name, fam)]
        if not a.no_refit:
            if fam == "ridge":
                pred = M.fit_ridge(df, all_labeled, name)
            elif fam == "rf":
                pred = M.fit_rf(df, all_labeled, name)
            elif fam == "sarimax":
                pred = M.fit_sarimax(df, name, len(df) - 1)
            elif fam == "lstm":
                pred = M.LstmPredictor(name, shared_final)
        m = res[(res.target == name) & (res.family == fam)].iloc[0]
        meta = dict(score=float(m.rmse), skill=float(b.skill), naive_rmse=float(b.naive_rmse),
                    metrics={k: clean(m[k]) for k in ("rmse", "mae", "r2")}, beats_naive=bool(b.beats_naive),
                    refit_on_all_data=not a.no_refit, train_rows=int(len(train)), val_rows=int(len(val)),
                    val_start=str(ts[val[0]]), val_end=str(ts[val[-1]]), trained_until=trained_until,
                    trained_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        folder = out / "models" / name
        M.save_artifact(pred, folder, meta)
        final[name] = (folder, dict(meta, family=fam))
        print(f"  {name:11s} -> {fam:8s} skill={b.skill:.3f}" + ("" if b.beats_naive else "  (does not beat naive!)"))
    best.to_csv(out / "best_models.csv", index=False)

    # ---------- 4) validation predictions (for the dashboard "actual vs predicted" chart)
    vp = []
    for _, b in best.iterrows():
        n = b.target
        vp.append(pd.DataFrame(dict(
            origin_time=ts.values[val], target_time=ts.values[val] + np.timedelta64(M.HORIZON, "h"),
            target=n, actual=y_val[n], predicted=preds[(n, b.best_family)], naive=preds[(n, "naive")],
            family=b.best_family)))
    pd.concat(vp).to_csv(out / "val_predictions.csv", index=False)

    # ---------- 5) Model Registry
    reg_log = []
    if project is not None and not a.no_registry:
        print("\nModel Registry ...")
        mr = project.get_model_registry()
        for name, (folder, meta) in final.items():
            try:
                action, why = register_if_better(mr, name, folder, meta)
            except Exception as e:
                action, why = "error", str(e)[:200]
            reg_log.append(dict(time=datetime.now(timezone.utc).isoformat(timespec="seconds"), target=name,
                                family=meta["family"], skill=meta["skill"], action=action, reason=why))
            print(f"  weather_{name:11s} {action}: {why}")
        pd.DataFrame(reg_log).to_csv(out / "registry_log.csv", index=False)
    else:
        print("\nModel Registry skipped (--csv or --no-registry). Models are saved here:", out / "models")

    # ---------- 6) SHAP
    if not a.no_shap:
        try:
            print("\nSHAP ...")
            shap_step({n: fitted[(n, "rf")] for n in M.TARGETS}, df, val, out)
        except Exception as e:
            print(f"  SHAP failed: {e}")

    # ---------- summary
    piv = res.pivot(index="target", columns="family", values="rmse")[[f for f in FAMILIES if f in set(res.family)]]
    print("\n=== Validation RMSE (lower = better) ===")
    print(piv.round(3).to_string())
    print("\n=== Best model per target (skill < 1 means better than naive) ===")
    print(best[["target", "best_family", "rmse", "naive_rmse", "skill", "beats_naive"]].round(3).to_string(index=False))
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min | output: {out}")


if __name__ == "__main__":
    main()
