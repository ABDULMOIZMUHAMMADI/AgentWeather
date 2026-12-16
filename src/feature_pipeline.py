"""Hourly feature pipeline (GitHub Actions) - SELF-HEALING version.

GitHub's cron is not guaranteed (runs can be late or skipped). So every run:
  1. Re-fetches the last 72 hours of data from Open-Meteo (missing hours fill themselves)
  2. Calls get_row() for the current hour (Open-Meteo primary, OpenWeather/AQICN fallback)
  3. Reads the last 96 hours from Hopsworks (for the rolling/lag windows)
  4. Combines everything and rebuilds the features (new data overrides the old row)
  5. Upserts the rows of the last 72 hours (this also creates the targets of the rows that are now 24 hours old)

If the cron stops for several hours the next run fills the gaps (up to 72 hours).
For longer gaps: python src/backfill.py
"""
from datetime import timedelta

import pandas as pd

from backfill import fetch_air_quality, fetch_weather
from features import RAW_COLS, build_features
from fetch_data import get_row
from utils import get_fg, get_fs

HISTORY_HOURS = 96   # how much history to read from Hopsworks (for the rolling/lag features)
HEAL_DAYS = 3        # how many days of Open-Meteo data to re-fetch (72 hours)


def recent_open_meteo(now_ts: pd.Timestamp) -> pd.DataFrame:
    """Open-Meteo data for the last 72 hours (the same functions as the backfill)."""
    w = fetch_weather(HEAL_DAYS)
    a = fetch_air_quality(HEAL_DAYS)
    raw = w.merge(a, on="timestamp", how="outer")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw[raw["timestamp"] <= now_ts]  # drop future hours
    return raw.reindex(columns=["timestamp"] + RAW_COLS)


def main():
    row = get_row()
    ts = pd.Timestamp(row["timestamp"])
    live = pd.DataFrame([row]).reindex(columns=["timestamp"] + RAW_COLS)
    live["timestamp"] = pd.to_datetime(live["timestamp"], utc=True)

    try:
        recent = recent_open_meteo(ts)
    except Exception as e:  # if Open-Meteo is down, continue with the live row only
        print(f"[WARN] recent Open-Meteo window failed ({e}); only the live row will be used")
        recent = pd.DataFrame(columns=["timestamp"] + RAW_COLS)

    fs = get_fs()
    fg = get_fg(fs)

    start = (ts - timedelta(hours=HISTORY_HOURS)).strftime("%Y-%m-%d %H:%M:%S")
    hist = fg.filter(fg.timestamp >= start).read()
    if hist.empty:
        raise SystemExit("The feature group is empty - run python src/backfill.py first")
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True)
    hist = hist[["timestamp"] + RAW_COLS + ["imputed_flag"]]

    # Priority (the last one wins): old stored row < fresh Open-Meteo window < current live row
    combined = pd.concat([hist, recent, live], ignore_index=True)
    combined = combined.dropna(subset=["timestamp"]).drop_duplicates("timestamp", keep="last")

    feats = build_features(combined)

    cutoff = ts - timedelta(hours=HEAL_DAYS * 24)
    to_insert = feats[feats["timestamp"] >= cutoff]
    fg.insert(to_insert, write_options={"wait_for_job": True})
    print(f"OK: {len(to_insert)} rows inserted/updated, latest = {ts}")


if __name__ == "__main__":
    main()