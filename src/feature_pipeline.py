"""Hourly feature pipeline (GitHub Actions) - SELF-HEALING version.

GitHub ka cron guaranteed nahi hota (runs late ya skip ho sakte hain). Is liye har run:
  1. Open-Meteo se pichle 72 ghante ka data dobara lata hai (missing ghante khud bhar jate hain)
  2. Abhi ke ghante ke liye get_row() (Open-Meteo primary, OpenWeather/AQICN fallback)
  3. Hopsworks se pichle 96 ghante parhta hai (rolling/lag windows ke liye)
  4. Sab jod kar features dobara banata hai (naya data purani row ko override karta hai)
  5. Pichle 72 ghante ki rows upsert karta hai (isse 24 ghante purani rows ke targets bhi ban jate hain)

Agar cron kai ghante band rahe to bhi agla run gaps bhar dega (72 ghante tak).
Us se lambe gap ke liye: python src/backfill.py
"""
from datetime import timedelta

import pandas as pd

from backfill import fetch_air_quality, fetch_weather
from features import RAW_COLS, build_features
from fetch_data import get_row
from utils import get_fg, get_fs

HISTORY_HOURS = 96   # Hopsworks se itna purana data parhna (rolling/lag ke liye)
HEAL_DAYS = 3        # Open-Meteo se itne din ka data dobara lena (72 ghante)


def recent_open_meteo(now_ts: pd.Timestamp) -> pd.DataFrame:
    """Pichle 72 ghante ka Open-Meteo data (backfill wale hi functions)."""
    w = fetch_weather(HEAL_DAYS)
    a = fetch_air_quality(HEAL_DAYS)
    raw = w.merge(a, on="timestamp", how="outer")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    raw = raw[raw["timestamp"] <= now_ts]  # future ke ghante hata do
    return raw.reindex(columns=["timestamp"] + RAW_COLS)


def main():
    row = get_row()
    ts = pd.Timestamp(row["timestamp"])
    live = pd.DataFrame([row]).reindex(columns=["timestamp"] + RAW_COLS)
    live["timestamp"] = pd.to_datetime(live["timestamp"], utc=True)

    try:
        recent = recent_open_meteo(ts)
    except Exception as e:  # Open-Meteo down ho to sirf live row se kaam chalao
        print(f"[WARN] recent Open-Meteo window failed ({e}); sirf live row use hogi")
        recent = pd.DataFrame(columns=["timestamp"] + RAW_COLS)

    fs = get_fs()
    fg = get_fg(fs)

    start = (ts - timedelta(hours=HISTORY_HOURS)).strftime("%Y-%m-%d %H:%M:%S")
    hist = fg.filter(fg.timestamp >= start).read()
    if hist.empty:
        raise SystemExit("Feature group khali hai - pehle python src/backfill.py chalao")
    hist["timestamp"] = pd.to_datetime(hist["timestamp"], utc=True)
    hist = hist[["timestamp"] + RAW_COLS + ["imputed_flag"]]

    # Priority (aakhri jeet-ta hai): purani stored row < taaza Open-Meteo window < abhi ki live row
    combined = pd.concat([hist, recent, live], ignore_index=True)
    combined = combined.dropna(subset=["timestamp"]).drop_duplicates("timestamp", keep="last")

    feats = build_features(combined)

    cutoff = ts - timedelta(hours=HEAL_DAYS * 24)
    to_insert = feats[feats["timestamp"] >= cutoff]
    fg.insert(to_insert, write_options={"wait_for_job": True})
    print(f"OK: {len(to_insert)} rows insert/update hue, latest = {ts}")


if __name__ == "__main__":
    main()