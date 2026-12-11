"""Hourly feature pipeline (GitHub Actions har ghante chalata hai).

1. Abhi ka data fetch (fetch_data.get_row)
2. Hopsworks se pichle 96 ghante uthao (rolling/lag ke liye)
3. Features dobara compute karo (is se 24 ghante purani row ka target bhi ban jata hai)
4. Pichle ~25 ghante ki rows Hopsworks mein upsert karo
"""
from datetime import timedelta

import pandas as pd

from features import RAW_COLS, build_features
from fetch_data import get_row
from utils import get_fg, get_fs

WINDOW_HOURS = 96


def main():
    row = get_row()
    ts = pd.Timestamp(row["timestamp"])
    new = pd.DataFrame([row]).reindex(columns=["timestamp"] + RAW_COLS)
    new["imputed_flag"] = 0

    fs = get_fs()
    fg = get_fg(fs)

    start = (ts - timedelta(hours=WINDOW_HOURS)).strftime("%Y-%m-%d %H:%M:%S")
    hist = fg.filter(fg.timestamp >= start).read()
    if hist.empty:
        raise SystemExit("Feature group khali hai - pehle python src/backfill.py chalao")
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True)
    hist = hist[["timestamp"] + RAW_COLS + ["imputed_flag"]]

    combined = pd.concat([hist, new], ignore_index=True)
    feats = build_features(combined)

    cutoff = ts - timedelta(hours=25)
    to_insert = feats[feats["timestamp"] >= cutoff]
    fg.insert(to_insert, write_options={"wait_for_job": True})
    print(f"OK: {len(to_insert)} rows insert/update hue, latest = {ts}")


if __name__ == "__main__":
    main()