"""Data access layer: the agents and the dashboard both read and write data through this file.

HopsStore  : the real system (Hopsworks Feature Store + Model Registry). All logs live in the Feature Store.
LocalStore : to run without Hopsworks (testing / demo). CSV files in `local_store/`.

Logs (all in the Feature Store, version 1):
  forecast_ledger : every model forecast (time, metric, forecast)
  agent_call_log  : every LLM call (prompt, response, latency, status)
  failure_log     : failed LLM calls only
  drift_log       : every drift check / event (time, metric, type, score, threshold, action)
  alerts          : alerts from the Alert Agent
  weather_reports : news-style reports from the Weather Report Agent
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LOG_VERSION = 1

# type: s=string, f=float, i=int, b=bool, t=timestamp(UTC)
LOGS = {
    "forecast_ledger": dict(time="run_time", cols=dict(
        id="s", run_time="t", origin_time="t", target_time="t", metric="s", forecast="f",
        model_family="s", model_version="s", model_skill="f")),
    "agent_call_log": dict(time="time", cols=dict(
        id="s", time="t", agent="s", model="s", prompt="s", response="s", latency_s="f",
        status="s", error="s", fallback_used="b")),
    "failure_log": dict(time="time", cols=dict(
        id="s", time="t", agent="s", model="s", status="s", error="s", latency_s="f", prompt_chars="i")),
    "drift_log": dict(time="time", cols=dict(
        id="s", time="t", metric="s", drift_type="s", score="f", threshold="f", drifted="b",
        action_taken="s", detail="s")),
    "alerts": dict(time="time", cols=dict(
        id="s", time="t", metric="s", severity="s", value="f", peak_time="t", rule="s",
        public="s", sensitive="s", workers="s", source="s", signature="s")),
    "weather_reports": dict(time="time", cols=dict(
        id="s", time="t", headline="s", report="s", source="s", n_alerts="i")),
}


def coerce(name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Fix the type of every column (otherwise Hopsworks raises a 'wrong type' error, like the earlier bigint/double problem)."""
    cols, out = LOGS[name]["cols"], pd.DataFrame()
    for c, t in cols.items():
        s = df[c] if c in df.columns else pd.Series([None] * len(df), index=df.index)
        if t == "t":
            out[c] = pd.to_datetime(s, utc=True)
        elif t == "f":
            out[c] = pd.to_numeric(s, errors="coerce").astype("float64")
        elif t == "i":
            out[c] = pd.to_numeric(s, errors="coerce").fillna(0).astype("int64")
        elif t == "b":
            out[c] = s.fillna(False).astype(bool)
        else:
            out[c] = s.where(s.notna(), "").astype(str)
    return out.reset_index(drop=True)


def empty_log(name: str) -> pd.DataFrame:
    return coerce(name, pd.DataFrame({c: [] for c in LOGS[name]["cols"]}))


WRITE_FAILURES = []   # log writes that failed in this run


class Store:
    """Interface."""

    def features(self, since=None) -> pd.DataFrame: ...
    def read_log(self, name, since=None, strict=False) -> pd.DataFrame: ...
    def write_log(self, name, df) -> None: ...
    def load_model(self, metric): ...   # -> (predictor, meta)

    @staticmethod
    def _since(df, name, since):
        if since is not None and len(df):
            df = df[df[LOGS[name]["time"]] >= pd.Timestamp(since)]
        return df.reset_index(drop=True)


class LocalStore(Store):
    """Test/demo mode: everything in a local folder."""

    def __init__(self, root=None, features_csv=None, models_dir=None):
        self.root = Path(root or ROOT / "local_store")
        self.root.mkdir(parents=True, exist_ok=True)
        self.features_csv = Path(features_csv or ROOT / "eda_output" / "data_snapshot.csv")
        self.models_dir = Path(models_dir or ROOT / "training_output" / "models")
        self.kind = "local"

    def features(self, since=None):
        df = pd.read_csv(self.features_csv)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        df = df.sort_values("timestamp")
        if since is not None:
            df = df[df["timestamp"] >= pd.Timestamp(since)]
        return df.reset_index(drop=True)

    def read_log(self, name, since=None, strict=False):
        p = self.root / f"{name}.csv"
        if not p.exists():
            return empty_log(name)
        return self._since(coerce(name, pd.read_csv(p)), name, since)

    def write_log(self, name, df):
        if df is None or len(df) == 0:
            return
        new = coerce(name, df)
        p = self.root / f"{name}.csv"
        if p.exists():
            new = pd.concat([coerce(name, pd.read_csv(p)), new]).drop_duplicates("id", keep="last")
        new.to_csv(p, index=False)

    def load_model(self, metric):
        import modeling as M
        folder = self.models_dir / metric
        pred = M.load_artifact(folder)
        import json
        return pred, json.loads((folder / "meta.json").read_text())


class HopsStore(Store):
    def __init__(self):
        import hopsworks
        from dotenv import load_dotenv
        load_dotenv()
        self.project = hopsworks.login(api_key_value=os.getenv("HOPSWORKS_API_KEY"))
        self.fs = self.project.get_feature_store()
        self.kind = "hopsworks"
        self._mr = None

    def features(self, since=None):
        from utils import get_fg
        fg = get_fg(self.fs)
        q = fg.filter(fg.timestamp >= pd.Timestamp(since).strftime("%Y-%m-%d %H:%M:%S")) if since is not None else fg
        df = q.read()
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df.sort_values("timestamp").reset_index(drop=True)

    def read_log(self, name, since=None, strict=False):
        """strict=True (dashboard): on a network/timeout error try 3 times, then raise (so an empty result is not cached).
        'Table not created yet / no data yet' (normal) returns an empty frame."""
        df, last = None, None
        for attempt in range(3 if strict else 1):
            try:
                fg = self.fs.get_feature_group(name, version=LOG_VERSION)
                df = fg.read()
                break
            except Exception as e:
                last = e
                msg = str(e)
                print(f"[WARN] read_log({name}): {type(e).__name__}: {msg[:200]}", file=sys.stderr)
                normal = any(k in msg for k in ("No delta logs", "does not exist", "not found", "404"))
                if normal or not strict:
                    return empty_log(name)
                time.sleep(3 * (attempt + 1))
        if df is None:
            if strict and last is not None:
                raise last
            return empty_log(name)
        return self._since(coerce(name, df), name, since) if len(df) else empty_log(name)

    def write_log(self, name, df):
        """Kafka/Hopsworks sometimes times out. 3 attempts; if it still fails the agent does not crash:
        the failure goes into WRITE_FAILURES and run_agents.py reports it clearly at the end."""
        if df is None or len(df) == 0:
            return
        data = coerce(name, df)
        last = None
        for attempt in range(3):
            try:
                fg = self.fs.get_or_create_feature_group(
                    name=name, version=LOG_VERSION, primary_key=["id"], event_time=LOGS[name]["time"],
                    stream=True, description=f"AgentWeather log: {name}")
                fg.insert(data, write_options={"wait_for_job": False})
                return
            except Exception as e:
                last = e
                print(f"[WARN] write_log({name}) attempt {attempt + 1}/3 failed: {type(e).__name__}: {str(e)[:150]}",
                      file=sys.stderr)
                time.sleep(5 * (attempt + 1))
        WRITE_FAILURES.append(f"{name}: {type(last).__name__}: {str(last)[:150]}")

    def load_model(self, metric):
        import modeling as M
        if self._mr is None:
            self._mr = self.project.get_model_registry()
        best = self._mr.get_best_model(f"weather_{metric}", "skill", "min")
        path = Path(best.download())
        folder = next(path.rglob("meta.json")).parent
        import json
        meta = json.loads((folder / "meta.json").read_text())
        meta["model_version"] = str(best.version)
        return M.load_artifact(folder), meta


def get_store(local=False) -> Store:
    from dotenv import load_dotenv
    load_dotenv()
    if local or not os.getenv("HOPSWORKS_API_KEY"):
        return LocalStore()
    return HopsStore()
