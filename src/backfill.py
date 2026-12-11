"""Din 2: purana data (Open-Meteo) lao, features + targets banao, Hopsworks mein save karo.

Chalane ka tareeqa:  python src/backfill.py
"""
from datetime import datetime, timezone

import pandas as pd
import requests

from features import build_features
from utils import get_fg, get_fs

LAT, LON = 24.86, 67.01  # Karachi
DAYS = 90  # Open-Meteo past_days ki limit 92 hai


def fetch_weather(days: int) -> pd.DataFrame:
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": LAT, "longitude": LON,
            "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,precipitation,"
                      "wind_speed_10m,wind_direction_10m,uv_index",
            "past_days": days, "forecast_days": 1,
            "timezone": "UTC", "wind_speed_unit": "ms",
        },
        timeout=60,
    )
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    return h.rename(columns={
        "time": "timestamp", "temperature_2m": "temp_c", "relative_humidity_2m": "humidity",
        "surface_pressure": "pressure", "precipitation": "rain_mm_1h",
        "wind_speed_10m": "wind_speed", "wind_direction_10m": "wind_deg",
    })


def fetch_air_quality(days: int) -> pd.DataFrame:
    r = requests.get(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        params={
            "latitude": LAT, "longitude": LON,
            "hourly": "us_aqi,pm2_5,pm10,nitrogen_dioxide,ozone",
            "past_days": days, "forecast_days": 1, "timezone": "UTC",
        },
        timeout=60,
    )
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    return h.rename(columns={
        "time": "timestamp", "us_aqi": "aqi", "pm2_5": "pm25",
        "nitrogen_dioxide": "no2", "ozone": "o3",
    })


def main():
    w = fetch_weather(DAYS)
    a = fetch_air_quality(DAYS)
    raw = w.merge(a, on="timestamp", how="outer")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)

    now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    raw = raw[raw["timestamp"] <= now_hour]  # future hours hata do
    print("Raw rows:", len(raw), "| range:", raw["timestamp"].min(), "->", raw["timestamp"].max())
    print("Missing values per column:\n", raw.isna().sum()[raw.isna().sum() > 0])

    feats = build_features(raw)
    print("Feature rows:", len(feats), "| columns:", len(feats.columns))
    print("Rows without target (sirf forecast ke liye):", feats["target_aqi"].isna().sum())

    fs = get_fs()
    fg = get_fg(fs)
    fg.insert(feats, write_options={"wait_for_job": True})
    print("Hopsworks mein save ho gaya:", len(feats), "rows")


if __name__ == "__main__":
    main()