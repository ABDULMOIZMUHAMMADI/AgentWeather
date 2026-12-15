"""Report ke liye agent performance ke numbers (logs se). Chalao:

    python src/report_stats.py            # Hopsworks se
    python src/report_stats.py --local    # local_store/ se (demo)

Output: terminal par + report/agent_performance.md (isay report.md mein paste/link karo).
Covers: LLM call failures, alert quality (kya alert sach nikla?), drift detection, forecast accuracy.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import modeling as M
from alert_rules import RULES
from store import get_store

ROOT = Path(__file__).resolve().parent.parent
RAW = {"aqi": "aqi", "heat": "temp_c", "cold": "temp_c", "heavy_rain": "rain_mm_1h", "rain_chance": "rain_mm_1h",
       "humid": "humidity", "dry": "humidity", "uv": "uv_index", "wind": "wind_speed"}


def md(df, floatfmt=3):
    if df.empty:
        return "_(no data yet)_\n"
    df = df.copy()
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:.{floatfmt}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines) + "\n"


def alert_quality(alerts, feats):
    """Alert 'sahi' tab hai jab peak_time ke +-3 ghante mein observed value ne rule ka threshold sach mein cross kiya."""
    rules = {(r["key"], sev): (thr, r["dir"]) for r in RULES for thr, sev, _ in r["levels"]}
    rows = []
    obs = feats.set_index("timestamp")
    for a in alerts.drop_duplicates("signature").itertuples():
        key = next((r["key"] for r in RULES for _, _, t in r["levels"] if t == a.rule), None)
        if key is None or key not in RAW or a.peak_time > obs.index.max():
            continue
        thr, direction = rules[(key, a.severity)]
        w = obs.loc[a.peak_time - pd.Timedelta(hours=3): a.peak_time + pd.Timedelta(hours=3), RAW[key]]
        if w.empty:
            continue
        hit = (w.max() >= thr) if direction == "max" else (w.min() <= thr)
        rows.append(dict(key=key, severity=a.severity, hit=bool(hit)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true")
    a = ap.parse_args()
    s = get_store(local=a.local)
    out = [f"# Agent performance (auto-generated, source: {s.kind})\n"]

    calls, fails = s.read_log("agent_call_log"), s.read_log("failure_log")
    out.append("## LLM calls\n")
    if len(calls):
        ok = calls["status"].eq("success")
        out.append(f"- Total calls: **{len(calls)}**, successful: **{ok.sum()}** ({ok.mean() * 100:.1f}%), "
                   f"fallback used: **{int(calls['fallback_used'].sum())}**\n"
                   f"- Latency of successful calls: mean {calls.loc[ok, 'latency_s'].mean():.2f}s, "
                   f"p95 {calls.loc[ok, 'latency_s'].quantile(.95):.2f}s\n" if ok.any() else
                   f"- Total calls: **{len(calls)}**, none successful\n")
        by = calls.groupby(["agent", "status"]).size().unstack(fill_value=0).reset_index()
        out.append(md(by))
        if len(fails):
            out.append("Failure reasons:\n")
            out.append(md(fails.groupby(["status", "error"]).size().reset_index(name="count").sort_values("count", ascending=False).head(10)))
    else:
        out.append("_(no LLM calls logged yet)_\n")

    feats = s.features()
    alerts = s.read_log("alerts")
    out.append("\n## Alert quality\n")
    if len(alerts):
        out.append(f"- Alerts raised: **{len(alerts.drop_duplicates('signature'))}** "
                   f"(LLM-written: {int((alerts['source'] == 'llm').sum())}, template fallback: {int((alerts['source'] == 'fallback').sum())})\n")
        out.append(md(alerts.groupby(["metric", "severity"]).size().reset_index(name="alerts")))
        q = alert_quality(alerts, feats)
        if len(q):
            out.append(f"Verified against observations (peak +-3h): **{q['hit'].mean() * 100:.0f}%** of {len(q)} alerts were confirmed "
                       f"(precision).\n")
            out.append(md(q.groupby("key")["hit"].agg(["count", "mean"]).reset_index().rename(columns={"mean": "precision"})))
        else:
            out.append("_(alerts abhi tak verify nahi ho sakte: unka peak time abhi aaya nahi)_\n")
    else:
        out.append("_(no alerts raised yet)_\n")

    drift = s.read_log("drift_log")
    out.append("\n## Drift detection\n")
    if len(drift):
        ev = drift[drift["drifted"]]
        out.append(f"- Checks logged: **{len(drift)}** over **{drift['time'].dt.floor('h').nunique()}** runs; "
                   f"drift events: **{len(ev)}** (data: {int((ev['drift_type'] == 'data').sum())}, "
                   f"model: {int((ev['drift_type'] == 'model').sum())})\n")
        out.append(md(drift.groupby(["drift_type", "metric"]).agg(mean_score=("score", "mean"), max_score=("score", "max"),
                                                                   events=("drifted", "sum")).reset_index()))
        if len(ev):
            out.append("Actions taken on events:\n")
            out.append(md(ev.groupby("action_taken").size().reset_index(name="count")))
    else:
        out.append("_(no drift checks logged yet)_\n")

    led = s.read_log("forecast_ledger")
    out.append("\n## Forecast accuracy (live, from the Forecast Ledger)\n")
    if len(led):
        led = led.sort_values("run_time").drop_duplicates(["origin_time", "metric"], keep="last")
        by_ts = M.prepare(feats).set_index("timestamp")
        rows = []
        for m, cfg in M.TARGETS.items():
            l = led[(led["metric"] == m) & (led["target_time"] <= by_ts.index.max())]
            if len(l) < 12:
                continue
            actual = by_ts[cfg["raw"]].reindex(l["target_time"]).values
            if cfg["kind"] == "prob":
                actual = (actual > M.RAIN_THRESHOLD_MM).astype(float)
            naive = by_ts[cfg["raw"]].reindex(l["origin_time"]).values
            if cfg["kind"] == "prob":
                naive = (naive > M.RAIN_THRESHOLD_MM).astype(float)
            ok = ~np.isnan(actual) & ~np.isnan(naive)
            em, en = M.evaluate(m, actual[ok], l["forecast"].values[ok]), M.evaluate(m, actual[ok], naive[ok])
            rows.append(dict(metric=m, n=int(ok.sum()), rmse=em["rmse"], mae=em["mae"], naive_rmse=en["rmse"],
                             skill=em["rmse"] / en["rmse"] if en["rmse"] > 0 else np.nan))
        out.append(md(pd.DataFrame(rows)))
    else:
        out.append("_(ledger empty)_\n")

    text = "\n".join(out)
    (ROOT / "report").mkdir(exist_ok=True)
    (ROOT / "report" / "agent_performance.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
