
import os
from datetime import datetime, timezone

import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()

LAT, LON = 24.86, 67.01  # Karachi
OW_KEY = os.getenv("OPENWEATHER_KEY")
AQ_TOKEN = os.getenv("AQICN_TOKEN")


def fetch_openweather():
    r = requests.get(
        "https://api.openweathermap.org/data/2.5/weather",
        params={"lat": LAT, "lon": LON, "appid": OW_KEY, "units": "metric"},
        timeout=20,
    )
    r.raise_for_status()
    d = r.json()
    return {
        "temp_c": d["main"]["temp"],
        "humidity": d["main"]["humidity"],
        "pressure": d["main"]["pressure"],
        "wind_speed": d["wind"]["speed"],
        "wind_deg": d["wind"].get("deg"),
        "rain_mm_1h": d.get("rain", {}).get("1h", 0.0),
    }


def fetch_aqicn():
    r = requests.get(
        f"https://api.waqi.info/feed/geo:{LAT};{LON}/",
        params={"token": AQ_TOKEN},
        timeout=20,
    )
    r.raise_for_status()
    d = r.json()["data"]
    iaqi = d.get("iaqi", {})
    return {
        "aqi": d.get("aqi"),
        "pm25": iaqi.get("pm25", {}).get("v"),
        "pm10": iaqi.get("pm10", {}).get("v"),
        "no2": iaqi.get("no2", {}).get("v"),
        "o3": iaqi.get("o3", {}).get("v"),
    }


def fetch_uv_and_rain_prob():
    """UV aur rain probability Open-Meteo se (free, key nahi chahiye)."""
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": LAT,
            "longitude": LON,
            "hourly": "uv_index,precipitation_probability",
            "forecast_days": 1,
            "timezone": "UTC",
        },
        timeout=20,
    )
    r.raise_for_status()
    h = r.json()["hourly"]
    hour = datetime.now(timezone.utc).hour
    return {
        "uv_index": h["uv_index"][hour],
        "rain_prob": h["precipitation_probability"][hour],
    }


def get_row():
    row = {"timestamp": datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)}
    # Har source alag try/except mein: ek fail ho to baaki chalein (missing -> baad mein impute)
    for fn in (fetch_openweather, fetch_aqicn, fetch_uv_and_rain_prob):
        try:
            row.update(fn())
        except Exception as e:
            print(f"[WARN] {fn.__name__} failed: {e}")
    return row


if __name__ == "__main__":
    df = pd.DataFrame([get_row()])
    print(df.T)