"""Offline tests for the agents (no Hopsworks, no Groq). Run:  python tests/test_agents.py

Required: training must have run first (models in training_output/models/), otherwise the model-based tests are skipped.
To use another folder:  AW_MODELS_DIR=/path/to/models python tests/test_agents.py
"""
import json
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import agents                      # noqa: E402
import alert_rules                 # noqa: E402
import modeling as M               # noqa: E402
from llm import LLM                # noqa: E402
from store import LocalStore       # noqa: E402

MODELS = Path(os.getenv("AW_MODELS_DIR", ROOT / "training_output" / "models"))
SNAPSHOT = ROOT / "eda_output" / "data_snapshot.csv"


# ---------------------------------------------------------------- fake LLM clients
def fake_client(responder):
    def create(**kw):
        text = responder(kw["messages"][-1]["content"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def good_responder(user):
    if "FORECAST SUMMARY:" not in user:      # alert prompt (the report prompt contains FORECAST SUMMARY)
        keys = re.findall(r'"key": "([a-z_]+)"', user)
        return json.dumps({"alerts": [dict(key=k, public=f"Public message for {k}: stay careful today.",
                                           sensitive_groups=f"Sensitive groups message for {k}: take extra care.",
                                           outdoor_workers=f"Outdoor workers message for {k}: take more breaks.")
                                      for k in keys]})
    return json.dumps({"headline": "Warm and hazy day ahead for Karachi",
                       "body": "Karachi will see warm, hazy conditions over the next 24 hours. " * 5})


def raising(_user):
    raise TimeoutError("simulated Groq timeout")


def bad_json(user):
    return "Sorry, here is some text but no JSON at all"


def new_store(tmp, snapshot=SNAPSHOT):
    return LocalStore(root=tmp, features_csv=snapshot, models_dir=MODELS)


def force_alerts(curve_fn):
    """The real forecast produces no alerts, so give the rules a crafted curve."""
    orig = alert_rules.evaluate_rules
    agents.evaluate_rules = lambda curve: orig(curve_fn(curve.copy()))
    return orig


# ---------------------------------------------------------------- tests
def test_rules():
    idx = pd.date_range("2026-12-12", periods=24, freq="h", tz="UTC")
    c = pd.DataFrame(dict(aqi=80.0, temp=25.0, precip=0.0, rain=0.1, humidity=50.0, uv=1.0, wind_speed=3.0,
                          wind_deg=180.0), index=idx)
    assert alert_rules.evaluate_rules(c) == [], "no alert expected in normal weather"
    c.loc[idx[5], "aqi"], c.loc[idx[6], "temp"], c.loc[idx[7], "uv"] = 230, 41, 9
    al = {a["key"]: a["severity"] for a in alert_rules.evaluate_rules(c)}
    assert al == {"aqi": "severe", "heat": "warning", "uv": "warning"}, al
    for a in alert_rules.evaluate_rules(c):
        t = alert_rules.fallback_alert_text(a)
        assert all(len(v) > 40 for v in t.values())
    print("OK  rules + fallback text")


def run_graph(store, llm, now, trigger=None):
    if trigger is not None:
        agents.github_trigger_orig = agents.github_trigger
    g = agents.build_graph(store, llm, pd.Timestamp(now), trigger or agents.github_trigger)
    out = g.invoke({"run_time": pd.Timestamp(now), "shared": agents.load_shared(store, pd.Timestamp(now)), "notes": []})
    agents.flush_llm_logs(store, llm)
    return out


def test_pipeline_llm_ok_then_fallback_then_state():
    now = pd.Timestamp("2026-12-11T17:00:00Z")
    orig = force_alerts(lambda c: c.assign(aqi=c["aqi"] + 150))          # AQI way too high
    try:
        # 1) LLM works
        tmp = Path(tempfile.mkdtemp()); s = new_store(tmp)
        out = run_graph(s, LLM(client=fake_client(good_responder), retries=0), now)
        assert out["curve"].shape == (24, 8), out["curve"].shape
        assert out["new_alerts"] and all(a["source"] == "llm" for a in out["new_alerts"])
        assert out["report"]["source"] == "llm"
        calls = s.read_log("agent_call_log")
        assert set(calls["status"]) == {"success"} and len(calls) == 2, calls[["agent", "status"]]
        assert (calls["latency_s"] >= 0).all() and calls["prompt"].str.len().min() > 50
        assert len(s.read_log("failure_log")) == 0
        led = s.read_log("forecast_ledger")
        assert len(led) == 24 * 8, len(led)
        print(f"OK  graph + LLM success | ledger={len(led)} rows | alerts={[a['key'] for a in out['new_alerts']]}")

        # 2) second run (same state): no new alert, no new report, no duplicate rows in the ledger
        out2 = run_graph(s, LLM(client=fake_client(good_responder), retries=0), now + pd.Timedelta(hours=1))
        assert out2["new_alerts"] == [], "alerts that were already sent must not be sent again"
        assert out2.get("report") is None, "no new report within 24 hours"
        assert len(s.read_log("forecast_ledger")) == 24 * 8, "the ledger must not contain duplicate rows"
        print("OK  shared state between runs (no duplicate alerts/report)")

        # 3) LLM timeout -> fallback + failure_log
        tmp = Path(tempfile.mkdtemp()); s = new_store(tmp)
        llm = LLM(client=fake_client(raising), retries=0)
        out = run_graph(s, llm, now)
        assert all(a["source"] == "fallback" and len(a["public"]) > 40 for a in out["new_alerts"])
        assert out["report"]["source"] == "fallback" and len(out["report"]["body"]) > 150
        fl = s.read_log("failure_log")
        assert len(fl) == 2 and set(fl["status"]) == {"failed"} and "Timeout" in fl["error"].iloc[0]
        assert s.read_log("agent_call_log")["fallback_used"].all()
        print("OK  LLM timeout -> fallback alerts/report, failure_log filled")

        # 4) LLM returns invalid JSON -> invalid_output -> fallback
        tmp = Path(tempfile.mkdtemp()); s = new_store(tmp)
        out = run_graph(s, LLM(client=fake_client(bad_json), retries=0), now)
        assert set(s.read_log("failure_log")["status"]) == {"invalid_output"}
        assert out["report"]["source"] == "fallback"
        print("OK  invalid LLM output -> fallback")

        # 5) no key (client None)
        tmp = Path(tempfile.mkdtemp()); s = new_store(tmp)
        out = run_graph(s, LLM(enabled=False), now)
        assert out["report"]["source"] == "fallback" and set(s.read_log("failure_log")["status"]) == {"skipped"}
        print("OK  LLM disabled -> fallback")
    finally:
        agents.evaluate_rules = orig


def make_ledger(store, now, last_ts, offset_by_metric):
    """Old (completed) forecasts whose actual value exists: error = offset."""
    df = M.prepare(store.features())
    by = df.set_index("timestamp")
    rows = []
    for metric, off in offset_by_metric.items():
        cfg = M.TARGETS[metric]
        for k in range(48):
            tt = last_ts - pd.Timedelta(hours=k)
            actual = by[cfg["raw"]].get(tt)
            if actual is None or pd.isna(actual):
                continue
            if cfg["kind"] == "prob":
                actual = float(actual > M.RAIN_THRESHOLD_MM)
            rows.append(dict(id=f"x|{metric}|{k}", run_time=now, origin_time=tt - pd.Timedelta(hours=24), target_time=tt,
                             metric=metric, forecast=float(actual) + off, model_family="test", model_version="t",
                             model_skill=0.8))
    store.write_log("forecast_ledger", pd.DataFrame(rows))


def test_drift():
    now = pd.Timestamp("2026-12-11T17:00:00Z"); last_ts = pd.Timestamp("2026-12-11T16:00:00Z")
    calls = []
    trig_ok = lambda reason: (calls.append(reason) or True, "ok")

    # --- model drift: AQI forecasts 200 points wrong
    tmp = Path(tempfile.mkdtemp()); s = new_store(tmp)
    make_ledger(s, now, last_ts, {"aqi": 200.0, "temp": 0.0})
    out = run_graph(s, LLM(enabled=False), now, trigger=trig_ok)
    d = s.read_log("drift_log")
    md = d[(d.drift_type == "model") & d.drifted]
    assert list(md["metric"]) == ["aqi"], d[d.drift_type == "model"][["metric", "score", "drifted"]]
    assert (md["action_taken"] == "triggered_training").all() and len(calls) == 1
    print(f"OK  model drift detected on aqi (ratio {md['score'].iloc[0]:.1f}) -> triggered_training")

    # --- cooldown: drift again 1 hour later, so no new trigger
    out = run_graph(s, LLM(enabled=False), now + pd.Timedelta(hours=1), trigger=trig_ok)
    d = s.read_log("drift_log")
    assert "alert_only_cooldown" in set(d["action_taken"]) and len(calls) == 1
    print("OK  drift cooldown (only one training trigger within 24h)")

    # --- no token: logged_only
    tmp = Path(tempfile.mkdtemp()); s = new_store(tmp)
    make_ledger(s, now, last_ts, {"aqi": 200.0})
    os.environ.pop("GITHUB_TOKEN", None)
    run_graph(s, LLM(enabled=False), now)
    assert "logged_only (no github token)" in set(s.read_log("drift_log")["action_taken"])
    print("OK  no GitHub token -> logged_only")

    # --- data drift: temperature +15 C in the live 48 hours
    df = pd.read_csv(SNAPSHOT); df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df.loc[df.index[-48:], "temp_c"] += 15
    tmpcsv = Path(tempfile.mkdtemp()) / "shifted.csv"; df.to_csv(tmpcsv, index=False)
    tmp = Path(tempfile.mkdtemp()); s = new_store(tmp, snapshot=tmpcsv)
    run_graph(s, LLM(enabled=False), now, trigger=trig_ok)
    d = s.read_log("drift_log"); dd = d[(d.drift_type == "data") & d.drifted]
    assert "temp" in set(dd["metric"]), d[d.drift_type == "data"][["metric", "score"]]
    print(f"OK  data drift detected on temp (KS {dd[dd.metric == 'temp']['score'].iloc[0]:.2f})")

    # --- normal data: no data drift
    tmp = Path(tempfile.mkdtemp()); s = new_store(tmp)
    run_graph(s, LLM(enabled=False), now, trigger=trig_ok)
    d = s.read_log("drift_log")
    print("    normal data KS scores:", {r.metric: round(r.score, 2) for r in d[d.drift_type == "data"].itertuples()})
    assert not d[(d.drift_type == "data")]["drifted"].any(), "false data-drift alarm on normal data"
    print("OK  no false data-drift alarm on normal data")


def test_agent_failure_isolation():
    """If no models are found the naive fallback still gives a forecast and the other agents still run."""
    now = pd.Timestamp("2026-12-11T17:00:00Z")
    tmp = Path(tempfile.mkdtemp())
    s = LocalStore(root=tmp, features_csv=SNAPSHOT, models_dir=tmp / "no_models")
    out = run_graph(s, LLM(enabled=False), now)
    assert out["curve"].shape == (24, 8)
    assert any("naive fallback" in n for n in out["notes"])
    assert set(s.read_log("forecast_ledger")["model_family"]) == {"naive_fallback"}
    print("OK  models missing -> naive fallback, pipeline alive")


if __name__ == "__main__":
    if not SNAPSHOT.exists():
        sys.exit(f"{SNAPSHOT} not found. Run first: python src/eda.py")
    test_rules()
    test_agent_failure_isolation()
    if not (MODELS / "aqi" / "meta.json").exists():
        print(f"SKIP model-based tests: no trained models in {MODELS} (run python src/training.py first)")
    else:
        test_pipeline_llm_ok_then_fallback_then_state()
        test_drift()
    print("\nALL TESTS PASSED")
