"""Din 4: Training pipeline.

Chalane ka tareeqa:
    python src/training.py                     # Hopsworks se data, models Model Registry mein
    python src/training.py --csv eda_output/data_snapshot.csv --no-registry   # bina Hopsworks ke test
    python src/training.py --skip-lstm --skip-sarimax                         # jaldi test (sirf Ridge/RF)

Kya hota hai:
  1. Feature Store se features + targets uthao (newest 24 rows ka target nahi hota, wo sirf forecast ke liye)
  2. TIME-BASED split: aakhri 14 din = validation, usse pehle ka data = train (beech mein 24 ghante ka gap,
     taake train ke targets validation period mein na jhankein)
  3. Har target ke liye 5 models: naive baseline (24 ghante pehle wali value), Ridge, Random Forest,
     SARIMAX, LSTM. Metrics: RMSE, MAE, R2
  4. Har target ka best model (naive ke ilawa) chuno, train+validation dono par dobara fit karo
  5. Model Registry: purane model ko sirf tab replace karo jab naya validation par behtar ho
     ("behtar" = naive baseline ke muqable skill, kyunki har din validation window badal jati hai)
  6. SHAP (Random Forest par) har target ke liye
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
    """Hopsworks Model Registry: naya model tab hi save hota hai jab skill behtar ho."""
    model_name = f"weather_{name}"
    try:
        best = mr.get_best_model(model_name, "skill", "min")
        old = (best.training_metrics or {}).get("skill")
    except Exception:
        best, old = None, None  # pehle koi model nahi tha
    new = meta["skill"]
    if old is not None and not (new < old):
        return "kept_old", f"naya skill {new:.3f} >= purana {old:.3f}"
    metrics = {k: clean(v) for k, v in dict(
        score=meta["score"], rmse=meta["metrics"]["rmse"], mae=meta["metrics"]["mae"],
        r2=meta["metrics"].get("r2"), skill=meta["skill"], naive_rmse=meta["naive_rmse"]).items()}
    metrics = {k: v for k, v in metrics.items() if v is not None}
    m = mr.python.create_model(name=model_name, metrics=metrics,
                               description=f"24h-ahead {name} forecast ({meta['family']}), "
                                           f"trained until {meta['trained_until']}")
    m.save(str(folder), keep_original_files=True)
    return "registered", f"skill {new:.3f}" + (f" (purana {old:.3f})" if old is not None else " (pehla model)")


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
    ap.add_argument("--csv", help="Hopsworks ke bajaye CSV se data (test ke liye)")
    ap.add_argument("--out-dir", default=str(ROOT / "training_output"))
    ap.add_argument("--val-days", type=int, default=14)
    ap.add_argument("--skip-lstm", action="store_true")
    ap.add_argument("--skip-sarimax", action="store_true")
    ap.add_argument("--no-refit", action="store_true", help="winner ko train+val par dobara fit mat karo")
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
        sys.exit(f"Training data bohat kam hai ({len(train)} rows). Kam az kam 7 din chahiye.")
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

    # ---------- 1) naive, Ridge, Random Forest, SARIMAX (har target alag)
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

    # ---------- 2) LSTM (ek model, sab targets)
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
        except Exception as e:  # tensorflow install/DLL masla ho to baqi models phir bhi chalein
            print(f"  LSTM skip: {type(e).__name__}: {str(e)[:150]}")
            print("  (pip install tensorflow  | Python 3.11 chahiye. Ya --skip-lstm se is step ko chhor do.)")

    res = pd.DataFrame(rows)
    naive = res[res.family == "naive"].set_index("target")["rmse"]
    res["skill"] = res.apply(lambda r: r.rmse / naive[r.target] if naive[r.target] > 0 else np.nan, axis=1)
    res.to_csv(out / "results.csv", index=False)

    # ---------- 3) har target ka best model (naive ke ilawa)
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
        print("\nLSTM ko train+validation par dobara fit kar raha hoon ...")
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
        print(f"  {name:11s} -> {fam:8s} skill={b.skill:.3f}" + ("" if b.beats_naive else "  (naive se behtar nahi!)"))
    best.to_csv(out / "best_models.csv", index=False)

    # ---------- 4) validation predictions (dashboard ke "actual vs predicted" ke liye)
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
        print("\nModel Registry skip (--csv ya --no-registry). Models yahan save hain:", out / "models")

    # ---------- 6) SHAP
    if not a.no_shap:
        try:
            print("\nSHAP ...")
            shap_step({n: fitted[(n, "rf")] for n in M.TARGETS}, df, val, out)
        except Exception as e:
            print(f"  SHAP fail hua: {e}")

    # ---------- summary
    piv = res.pivot(index="target", columns="family", values="rmse")[[f for f in FAMILIES if f in set(res.family)]]
    print("\n=== Validation RMSE (kam = behtar) ===")
    print(piv.round(3).to_string())
    print("\n=== Best model per target (skill < 1 matlab naive se behtar) ===")
    print(best[["target", "best_family", "rmse", "naive_rmse", "skill", "beats_naive"]].round(3).to_string(index=False))
    print(f"\nTotal time: {(time.time() - t_start) / 60:.1f} min | output: {out}")


if __name__ == "__main__":
    main()
