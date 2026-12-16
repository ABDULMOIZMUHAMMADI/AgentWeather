"""AgentWeather - live data fetch (hourly) with source fusion.

Fusion strategy (use this in the report):
  - PRIMARY: Open-Meteo. The backfill data also came from it, so training and live data
    come from the same source (consistent, no false drift alarms).
  - FALLBACK (source priority): OpenWeather fills the missing weather values,
    AQICN only fills a missing AQI.
  - The AQICN pm25/pm10/no2/o3 values are AQI sub-indices (not ug/m3), Open-Meteo's are ug/m3.
    Because the units differ, the fallback is NOT used for pollutants.
  - A cross-check of the three sources is printed to the console (source disagreement).
"""
import math
import os
import time
from datetime import datetime, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

LAT, LON = 24.86, 67.01  # Karachi
OW_KEY = os.getenv("OPENWEATHER_KEY")
AQ_TOKEN = os.getenv("AQICN_TOKEN")

FILL_FROM_OPENWEATHER = ["temp_c", "humidity", "pressure", "wind_speed", "wind_deg", "rain_mm_1h"]
FILL_FROM_AQICN = ["aqi"]


def _get_json(url, params, tries=3):
    """Tries the API call 3 times (for temporary downtime)."""
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(2 * (i + 1))
    raise last


def _missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


# ---------- primary: Open-Meteo ----------
def fetch_open_meteo_weather(ts):
    h = _get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": LAT, "longitude": LON,
            "hourly": "temperature_2m,relative_humidity_2m,surface_pressure,precipitation,"
                      "wind_speed_10m,wind_direction_10m,uv_index,precipitation_probability",
            "past_days": 1, "forecast_days": 1, "timezone": "UTC", "wind_speed_unit": "ms",
        },
    )["hourly"]
    i = h["time"].index(ts.strftime("%Y-%m-%dT%H:00"))
    return {
        "temp_c": h["temperature_2m"][i],
        "humidity": h["relative_humidity_2m"][i],
        "pressure": h["surface_pressure"][i],
        "rain_mm_1h": h["precipitation"][i],
        "wind_speed": h["wind_speed_10m"][i],
        "wind_deg": h["wind_direction_10m"][i],
        "uv_index": h["uv_index"][i],
        "rain_prob": h["precipitation_probability"][i],  # only for the dashboard/info
    }


def fetch_open_meteo_air(ts):
    h = _get_json(
        "https://air-quality-api.open-meteo.com/v1/air-quality",
        {
            "latitude": LAT, "longitude": LON,
            "hourly": "us_aqi,pm2_5,pm10,nitrogen_dioxide,ozone",
            "past_days": 1, "forecast_days": 1, "timezone": "UTC",
        },
    )["hourly"]
    i = h["time"].index(ts.strftime("%Y-%m-%dT%H:00"))
    return {
        "aqi": h["us_aqi"][i],
        "pm25": h["pm2_5"][i],
        "pm10": h["pm10"][i],
        "no2": h["nitrogen_dioxide"][i],
        "o3": h["ozone"][i],
    }


# ---------- fallback: OpenWeather, AQICN ----------
def fetch_openweather(ts=None):
    d = _get_json(
        "https://api.openweathermap.org/data/2.5/weather",
        {"lat": LAT, "lon": LON, "appid": OW_KEY, "units": "metric"},
    )
    return {
        "temp_c": d["main"]["temp"],
        "humidity": d["main"]["humidity"],
        "pressure": d["main"]["pressure"],
        "wind_speed": d["wind"]["speed"],
        "wind_deg": d["wind"].get("deg"),
        "rain_mm_1h": d.get("rain", {}).get("1h", 0.0),
    }


def fetch_aqicn(ts=None):
    d = _get_json(f"https://api.waqi.info/feed/geo:{LAT};{LON}/", {"token": AQ_TOKEN})["data"]
    return {"aqi": d.get("aqi")}


def get_row(verbose=True):
    ts = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    # every source in its own try/except: if one fails the others continue
    res = {}
    for fn in (fetch_open_meteo_weather, fetch_open_meteo_air, fetch_openweather, fetch_aqicn):
        try:
            res[fn.__name__] = fn(ts)
        except Exception as e:
            print(f"[WARN] {fn.__name__} failed: {e}")
            res[fn.__name__] = {}

    om = {**res["fetch_open_meteo_weather"], **res["fetch_open_meteo_air"]}
    ow, aq = res["fetch_openweather"], res["fetch_aqicn"]

    row = {"timestamp": ts, **om}
    filled = {}
    for k in FILL_FROM_OPENWEATHER:
        if _missing(row.get(k)) and not _missing(ow.get(k)):
            row[k], filled[k] = ow[k], "openweather"
    for k in FILL_FROM_AQICN:
        if _missing(row.get(k)) and not _missing(aq.get(k)):
            row[k], filled[k] = aq[k], "aqicn"

    if verbose:
        if filled:
            print("[INFO] values filled by the fallback:", filled)
        for label, k, other, name in (("Temp", "temp_c", ow, "OpenWeather"), ("AQI", "aqi", aq, "AQICN")):
            a, b = om.get(k), other.get(k)
            if not _missing(a) and not _missing(b):
                print(f"[CHECK] {label}: Open-Meteo={a} vs {name}={b} (diff {b - a:+.1f})")
    return row


if __name__ == "__main__":
    print(pd.DataFrame([get_row()]).T)