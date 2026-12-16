"""4 agents in one LangGraph graph (runs every hour, after the ingestion).

    START -> forecast -> alert -> [report if there is a new alert or no report for 24 hours] -> drift -> END

How state is shared "between runs": at the start of every run `load_shared()` reads the previous state from the
Feature Store logs (Forecast Ledger, alerts, reports, drift log): which alerts were already sent,
when the last report was written, when the last training trigger happened. Every agent writes its output back to the logs.

  Forecast Agent : latest features + best models from the Model Registry -> forecast for the next 24 hours -> Forecast Ledger
  Alert Agent    : FIXED rules (alert_rules.py) -> LLM writes text for 3 audiences (fallback: template)
  Report Agent   : LLM writes a news-style report (fallback: template). Once a day + after every new alert
  Drift Agent    : data drift (live vs training features, KS test) + model drift (recent error vs validation error)
                   if a threshold is crossed: alert the team (GitHub issue) and trigger an extra training run
"""
import json
import os
import uuid
from datetime import timedelta
from typing import Any, TypedDict

import numpy as np
import pandas as pd
from langgraph.graph import END, START, StateGraph

import modeling as M
from alert_rules import SEV_ORDER, compass, evaluate_rules, fallback_alert_text, fmt_value, local_time

DATA_DRIFT_KS = 0.50          # KS statistic above this -> data drift (the Sep-Dec seasonal difference reaches about 0.4)
MODEL_DRIFT_RATIO = 1.5       # recent RMSE / validation RMSE above this -> model drift
MODEL_DRIFT_RATIO_RAIN = 5.0  # rain metrics are very noisy
MIN_DRIFT_SAMPLES = 12
DRIFT_COOLDOWN_H = 24
STALE_HOURS = 3
REPORT_EVERY_H = 24
LIVE_WINDOW_H = 48

DATA_DRIFT_COLS = {"aqi": "aqi", "temp": "temp_c", "humidity": "humidity", "uv": "uv_index",
                   "wind_speed": "wind_speed", "precip": "rain_mm_1h", "wind_deg": "wind_sin"}


class State(TypedDict, total=False):
    run_time: Any
    shared: dict
    features: Any
    models: dict
    curve: Any
    current: dict
    alerts: list
    new_alerts: list
    report: dict
    drift: list
    notes: list


def _uid():
    return str(uuid.uuid4())


def _note(state, msg):
    return list(state.get("notes", [])) + [msg]


def safe(name):
    """If one agent fails the others keep running (and the reason for the failure goes into the notes)."""
    def deco(fn):
        def wrapper(state):
            try:
                return fn(state)
            except Exception as e:
                return {"notes": _note(state, f"{name} FAILED: {type(e).__name__}: {e}")}
        wrapper.__name__ = fn.__name__
        return wrapper
    return deco


# ============================================================ shared state (from the logs)
def load_shared(store, now):
    alerts = store.read_log("alerts", since=now - timedelta(hours=36))
    reports = store.read_log("weather_reports", since=now - timedelta(hours=72))
    drift = store.read_log("drift_log", since=now - timedelta(hours=72))
    trig = drift[drift["action_taken"].str.startswith("triggered_training")] if len(drift) else drift
    return dict(
        known_signatures=set(alerts["signature"]) if len(alerts) else set(),
        last_report_time=reports["time"].max() if len(reports) else None,
        last_training_trigger=trig["time"].max() if len(trig) else None,
    )


# ============================================================ 1) Forecast Agent
def make_forecast_node(store, now):
    @safe("forecast_agent")
    def node(state):
        notes = state.get("notes", [])
        df = M.prepare(store.features(since=now - timedelta(days=14)))
        if len(df) < 48:
            raise RuntimeError(f"too few features ({len(df)} rows)")
        last_ts = df["timestamp"].iloc[-1]
        if now - last_ts > timedelta(hours=STALE_HOURS):
            notes = notes + [f"STALE DATA: latest feature row {last_ts:%Y-%m-%d %H:%M} UTC (ingestion fail?)"]
        idx = np.arange(len(df) - M.HORIZON, len(df))      # newest 24 rows: no target yet, only used for the forecast
        origins = df["timestamp"].iloc[idx].reset_index(drop=True)
        targets = origins + pd.Timedelta(hours=M.HORIZON)

        models, curve, rows = {}, {}, []
        for metric in M.TARGETS:
            try:
                pred, meta = store.load_model(metric)
                vals = pred.predict(df, idx)
            except Exception as e:
                notes = notes + [f"{metric}: model load/predict fail ({type(e).__name__}: {str(e)[:120]}) -> naive fallback"]
                pred, meta = M.NaivePredictor(metric), {}
                vals = pred.predict(df, idx)
            family = meta.get("family", "naive_fallback")
            version = str(meta.get("model_version", meta.get("trained_at", "none")))
            models[metric] = (pred, meta)
            curve[metric] = np.asarray(vals, float)
            for o, v in zip(origins, vals):
                rows.append(dict(id=f"{o.isoformat()}|{metric}|{version}", run_time=now, origin_time=o,
                                 target_time=o + pd.Timedelta(hours=M.HORIZON), metric=metric, forecast=float(v),
                                 model_family=family, model_version=version, model_skill=meta.get("skill", np.nan)))
        curve = pd.DataFrame(curve, index=pd.DatetimeIndex(targets, name="target_time"))

        # only new (origin, metric, model version) rows go into the Forecast Ledger
        ledger = pd.DataFrame(rows)
        have = store.read_log("forecast_ledger", since=now - timedelta(hours=72))
        new_rows = ledger[~ledger["id"].isin(set(have["id"]))] if len(have) else ledger
        store.write_log("forecast_ledger", new_rows)
        cur = df.iloc[-1]
        current = {k: float(cur[v]) for k, v in dict(
            aqi="aqi", temp="temp_c", humidity="humidity", uv="uv_index", wind_speed="wind_speed",
            wind_deg="wind_deg", precip="rain_mm_1h").items()}
        current["time"] = last_ts
        return dict(features=df, models=models, curve=curve, current=current,
                    notes=notes + [f"forecast: {len(new_rows)} new ledger rows"])
    return node


# ============================================================ 2) Alert Agent
ALERT_SYSTEM = (
    "You are the Alert Agent of a public weather service for Karachi, Pakistan. You write short, calm, "
    "practical safety messages. Use ONLY the numbers provided and never invent data. Reply with JSON only.")


def _valid_alert_json(expected_keys):
    def check(o):
        items = o.get("alerts") if isinstance(o, dict) else None
        if not isinstance(items, list) or {i.get("key") for i in items} != set(expected_keys):
            return False
        return all(isinstance(i.get(f), str) and len(i[f].strip()) >= 15
                   for i in items for f in ("public", "sensitive_groups", "outdoor_workers"))
    return check


def make_alert_node(store, llm, now):
    @safe("alert_agent")
    def node(state):
        if state.get("curve") is None:
            return {"notes": _note(state, "alert: no forecast, skipped")}
        alerts = evaluate_rules(state["curve"])
        known = state["shared"]["known_signatures"]
        new = [a for a in alerts if a["signature"] not in known]
        texts = {}
        if new:
            payload = [dict(key=a["key"], severity=a["severity"], rule=a["rule"], expected=fmt_value(a),
                            around=local_time(a["peak_time"]) + " PKT") for a in new]
            user = ("Write alert messages for these hazards. For EACH alert give three messages (max 2 sentences each): "
                    "'public' (general public), 'sensitive_groups' (children, elderly, asthma/heart patients, pregnant "
                    "women) and 'outdoor_workers'. Return JSON: "
                    '{"alerts":[{"key":"...","public":"...","sensitive_groups":"...","outdoor_workers":"..."}]}\n\n'
                    f"ALERTS:\n{json.dumps(payload, indent=1)}")
            obj = llm.call_json("alert_agent", ALERT_SYSTEM, user, validate=_valid_alert_json([a["key"] for a in new]))
            if obj:
                texts = {i["key"]: i for i in obj["alerts"]}
        rows = []
        for a in new:
            t = texts.get(a["key"])
            if t:
                a.update(public=t["public"], sensitive=t["sensitive_groups"], workers=t["outdoor_workers"], source="llm")
            else:
                a.update(source="fallback", **fallback_alert_text(a))
            rows.append(dict(id=_uid(), time=now, metric=a["metric"], severity=a["severity"], value=a["value"],
                             peak_time=a["peak_time"], rule=a["rule"], public=a["public"], sensitive=a["sensitive"],
                             workers=a["workers"], source=a["source"], signature=a["signature"]))
        store.write_log("alerts", pd.DataFrame(rows))
        return dict(alerts=alerts, new_alerts=new, notes=_note(state, f"alerts: {len(alerts)} active, {len(new)} new"))
    return node


# ============================================================ 3) Weather Report Agent
def aqi_category(v):
    return ("Good" if v <= 50 else "Moderate" if v <= 100 else "Unhealthy for Sensitive Groups" if v <= 150
            else "Unhealthy" if v <= 200 else "Very Unhealthy" if v <= 300 else "Hazardous")


def curve_summary(curve):
    c = curve
    def mm(m, fmt="{:.0f}"):
        return dict(min=float(c[m].min()), max=float(c[m].max()),
                    peak_at=local_time(c[m].idxmax()) + " PKT")
    s = dict(window=f"{local_time(c.index[0])} to {local_time(c.index[-1])} PKT",
             temperature_c=mm("temp"), humidity_pct=mm("humidity"), aqi=mm("aqi"), uv_index=mm("uv"),
             wind_speed_kmh=dict(avg=float(c["wind_speed"].mean() * 3.6), max=float(c["wind_speed"].max() * 3.6)),
             wind_from=compass(np.rad2deg(np.arctan2(np.sin(np.deg2rad(c["wind_deg"])).mean(),
                                                     np.cos(np.deg2rad(c["wind_deg"])).mean()))),
             rain_chance_peak_pct=float(c["rain"].max() * 100), rain_max_mm_per_h=float(c["precip"].max()))
    s["aqi"]["category_at_peak"] = aqi_category(s["aqi"]["max"])
    return s


def fallback_report(s, alerts):
    t, a, u = s["temperature_c"], s["aqi"], s["uv_index"]
    head = (f"Karachi outlook: {t['min']:.0f} to {t['max']:.0f} C, air quality {a['category_at_peak'].lower()}"
            + (f", {len(alerts)} weather alert{'s' if len(alerts) != 1 else ''} active" if alerts else ""))
    body = (f"Karachi's forecast for {s['window']}: temperatures will range from {t['min']:.0f} to {t['max']:.0f} C, "
            f"peaking around {t['peak_at']}. Humidity will stay between {s['humidity_pct']['min']:.0f}% and "
            f"{s['humidity_pct']['max']:.0f}%. Winds will blow mainly from the {s['wind_from']} at about "
            f"{s['wind_speed_kmh']['avg']:.0f} km/h, gusting up to {s['wind_speed_kmh']['max']:.0f} km/h. "
            f"The UV index will reach {u['max']:.0f} during the day. ")
    body += (f"There is a {s['rain_chance_peak_pct']:.0f}% peak chance of rain." if s["rain_chance_peak_pct"] >= 20
             else "Dry conditions are expected, with little chance of rain. ")
    body += (f" Air quality is forecast between AQI {a['min']:.0f} and {a['max']:.0f} ({a['category_at_peak']} at the worst).")
    if alerts:
        body += " Active alerts: " + "; ".join(f"{x['severity']} - {x['rule']}" for x in alerts) + "."
    return dict(headline=head, body=body)


REPORT_SYSTEM = (
    "You are a news weather presenter writing for a Karachi, Pakistan audience. Write in a clear news style. "
    "Use ONLY the numbers provided and never invent data. Reply with JSON only.")


def make_report_node(store, llm, now):
    @safe("report_agent")
    def node(state):
        if state.get("curve") is None:
            return {"notes": _note(state, "report: no forecast, skipped")}
        s = curve_summary(state["curve"])
        alerts = state.get("alerts", [])
        user = ("Write ONE news-style weather report (110-170 words) for the next 24 hours, covering temperature, "
                "humidity, rain, UV, wind and air quality, and mention the active alerts if any. Return JSON: "
                '{"headline":"...","body":"..."}\n\n'
                f"FORECAST SUMMARY:\n{json.dumps(s, indent=1)}\n\n"
                f"ACTIVE ALERTS:\n{json.dumps([dict(severity=a['severity'], rule=a['rule'], expected=fmt_value(a)) for a in alerts])}")
        ok = lambda o: (isinstance(o, dict) and isinstance(o.get("headline"), str) and len(o["headline"]) >= 8
                        and isinstance(o.get("body"), str) and len(o["body"]) >= 150)
        obj = llm.call_json("report_agent", REPORT_SYSTEM, user, validate=ok)
        source = "llm" if obj else "fallback"
        rep = dict(headline=obj["headline"], body=obj["body"]) if obj else fallback_report(s, alerts)
        store.write_log("weather_reports", pd.DataFrame([dict(
            id=_uid(), time=now, headline=rep["headline"], report=rep["body"], source=source, n_alerts=len(alerts))]))
        return dict(report=dict(rep, source=source), notes=_note(state, f"report: {source}"))
    return node


# ============================================================ 4) Drift Agent
def github_trigger(reason: str):
    """Extra training trigger (repository_dispatch) + GitHub issue for the team. Only runs inside GitHub Actions."""
    import requests
    token, repo = os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not token or not repo:
        return False, "no github token (local run)"
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    try:
        r = requests.post(f"https://api.github.com/repos/{repo}/dispatches", headers=h, timeout=20,
                          json={"event_type": "drift-detected", "client_payload": {"reason": reason[:500]}})
        ok = r.status_code in (200, 201, 204)
        msg = f"dispatch HTTP {r.status_code}"
    except Exception as e:
        ok, msg = False, f"{type(e).__name__}: {e}"
    try:   # team alert (best effort)
        requests.post(f"https://api.github.com/repos/{repo}/issues", headers=h, timeout=20,
                      json={"title": "Drift detected: extra model training requested",
                            "body": f"The Drift Agent detected drift and requested a training run.\n\n{reason}"})
    except Exception:
        pass
    return ok, msg


def _ks(ref, live):
    from scipy.stats import ks_2samp
    r = ks_2samp(np.asarray(ref, float), np.asarray(live, float))
    return float(r.statistic)


def make_drift_node(store, now, trigger=github_trigger):
    @safe("drift_agent")
    def node(state):
        df, models = state.get("features"), state.get("models")
        if df is None:
            return {"notes": _note(state, "drift: no features, skipped")}
        results = []

        # ---- data drift: live (last 48 hours) vs training features
        full = M.prepare(store.features())
        live_start = df["timestamp"].iloc[-LIVE_WINDOW_H]
        trained_until = None
        for _, meta in (models or {}).values():
            if meta.get("trained_until"):
                trained_until = pd.Timestamp(meta["trained_until"])
                break
        ref = full[full["timestamp"] < live_start]
        if trained_until is not None:
            ref = ref[ref["timestamp"] <= trained_until]
        live = full[full["timestamp"] >= live_start]
        for metric, col in DATA_DRIFT_COLS.items():
            if len(ref) < 100 or len(live) < MIN_DRIFT_SAMPLES:
                break
            score = _ks(ref[col], live[col])
            results.append(dict(metric=metric, drift_type="data", score=score, threshold=DATA_DRIFT_KS,
                                drifted=score > DATA_DRIFT_KS, detail=f"KS stat, live n={len(live)} vs train n={len(ref)}"))

        # ---- model drift: recent forecast error vs usual (validation) error
        ledger = store.read_log("forecast_ledger", since=now - timedelta(hours=96))
        if len(ledger):
            ledger = ledger.sort_values("run_time").drop_duplicates(["origin_time", "metric"], keep="last")
            by_ts = df.set_index("timestamp")
            last_ts = df["timestamp"].iloc[-1]
            for metric, cfg in M.TARGETS.items():
                led = ledger[(ledger["metric"] == metric) & (ledger["target_time"] <= last_ts)
                             & (ledger["target_time"] >= last_ts - timedelta(hours=72))]
                meta = (models or {}).get(metric, (None, {}))[1]
                val_rmse = meta.get("score")
                if len(led) < MIN_DRIFT_SAMPLES or not val_rmse or val_rmse <= 1e-6:
                    results.append(dict(metric=metric, drift_type="model", score=np.nan, threshold=np.nan, drifted=False,
                                        detail=f"not enough data or no model meta (samples={len(led)})"))
                    continue
                actual = by_ts[cfg["raw"]].reindex(led["target_time"]).values
                if cfg["kind"] == "prob":
                    actual = (actual > M.RAIN_THRESHOLD_MM).astype(float)
                ok = ~np.isnan(actual)
                m = M.evaluate(metric, actual[ok], led["forecast"].values[ok])
                ratio = m["rmse"] / val_rmse
                thr = MODEL_DRIFT_RATIO_RAIN if metric in ("precip", "rain") else MODEL_DRIFT_RATIO
                results.append(dict(metric=metric, drift_type="model", score=float(ratio), threshold=thr,
                                    drifted=bool(ratio > thr),
                                    detail=f"recent RMSE {m['rmse']:.3f} vs validation RMSE {val_rmse:.3f} (n={int(ok.sum())})"))

        # ---- action
        drifted = [r for r in results if r["drifted"]]
        action = "none"
        if drifted:
            last = state["shared"]["last_training_trigger"]
            if last is not None and now - pd.Timestamp(last) < timedelta(hours=DRIFT_COOLDOWN_H):
                action = "alert_only_cooldown"
            else:
                reason = "; ".join(f"{r['drift_type']} drift on {r['metric']} (score {r['score']:.2f} > {r['threshold']})"
                                   for r in drifted)
                ok, msg = trigger(reason)
                action = "triggered_training" if ok else ("logged_only (no github token)" if "no github" in msg
                                                          else f"trigger_failed: {msg}")
        rows = [dict(id=_uid(), time=now, metric=r["metric"], drift_type=r["drift_type"], score=r["score"],
                     threshold=r["threshold"], drifted=r["drifted"], action_taken=action if r["drifted"] else "none",
                     detail=r["detail"]) for r in results]
        store.write_log("drift_log", pd.DataFrame(rows))
        return dict(drift=rows, notes=_note(state, f"drift: {len(drifted)} drifted of {len(results)} checks, action={action}"))
    return node


# ============================================================ graph
def build_graph(store, llm, now, trigger=github_trigger, force_report=False):
    def route(state):
        last = state["shared"]["last_report_time"]
        due = last is None or now - pd.Timestamp(last) >= timedelta(hours=REPORT_EVERY_H)
        return "report" if (force_report or state.get("new_alerts") or due) else "drift"

    g = StateGraph(State)
    g.add_node("forecast", make_forecast_node(store, now))
    g.add_node("alert", make_alert_node(store, llm, now))
    g.add_node("report", make_report_node(store, llm, now))
    g.add_node("drift", make_drift_node(store, now, trigger))
    g.add_edge(START, "forecast")
    g.add_edge("forecast", "alert")
    g.add_conditional_edges("alert", route, {"report": "report", "drift": "drift"})
    g.add_edge("report", "drift")
    g.add_edge("drift", END)
    return g.compile()


def flush_llm_logs(store, llm):
    """Every LLM call -> agent_call_log; failed calls -> failure_log as well."""
    if not llm.records:
        return
    calls = pd.DataFrame(llm.records)
    store.write_log("agent_call_log", calls)
    bad = calls[calls["status"].isin(["failed", "invalid_output", "skipped"])]
    if len(bad):
        store.write_log("failure_log", bad.assign(prompt_chars=bad["prompt"].str.len()))
    llm.records.clear()


def run(store, llm, now, force_report=False):
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    graph = build_graph(store, llm, now, force_report=force_report)
    out = graph.invoke({"run_time": now, "shared": load_shared(store, now), "notes": []})
    flush_llm_logs(store, llm)
    return out
