"""FIXED rules of the Alert Agent (no LLM, plain thresholds) + fallback text for when the LLM fails.

Every rule is applied to the next-24-hours forecast curve (max or min). Every rule has 3 levels:
advisory < warning < severe. Thresholds: AQI (US EPA), UV (WHO), wind (Beaufort), heat/cold (suited to Karachi).
"""
from datetime import timedelta, timezone

import numpy as np
import pandas as pd

PKT = timezone(timedelta(hours=5))
SEV_ORDER = {"advisory": 1, "warning": 2, "severe": 3}

# key, metric, dir, [(threshold, severity, text)] (highest severity first), unit
RULES = [
    dict(key="aqi", metric="aqi", dir="max", unit="AQI", levels=[
        (201, "severe", "Very unhealthy air quality (AQI >= 201)"),
        (151, "warning", "Unhealthy air quality (AQI >= 151)"),
        (101, "advisory", "Unhealthy for sensitive groups (AQI >= 101)")]),
    dict(key="heat", metric="temp", dir="max", unit="C", levels=[
        (45, "severe", "Extreme heat (>= 45 C)"),
        (40, "warning", "Very hot weather (>= 40 C)"),
        (35, "advisory", "Hot weather (>= 35 C)")]),
    dict(key="cold", metric="temp", dir="min", unit="C", levels=[
        (0, "severe", "Freezing temperature (<= 0 C)"),
        (5, "warning", "Very cold weather (<= 5 C)"),
        (10, "advisory", "Cold weather (<= 10 C)")]),
    dict(key="heavy_rain", metric="precip", dir="max", unit="mm/h", levels=[
        (7.6, "severe", "Heavy rainfall (>= 7.6 mm/h)"),
        (2.5, "warning", "Moderate rainfall (>= 2.5 mm/h)"),
        (0.5, "advisory", "Light rain expected (>= 0.5 mm/h)")]),
    dict(key="rain_chance", metric="rain", dir="max", unit="prob", levels=[
        (0.8, "warning", "Rain very likely (probability >= 80%)"),
        (0.6, "advisory", "Rain likely (probability >= 60%)")]),
    dict(key="humid", metric="humidity", dir="max", unit="%", levels=[
        (95, "warning", "Extremely humid (>= 95%)"),
        (90, "advisory", "Very humid (>= 90%)")]),
    dict(key="dry", metric="humidity", dir="min", unit="%", levels=[
        (15, "warning", "Extremely dry air (<= 15%)"),
        (20, "advisory", "Very dry air (<= 20%)")]),
    dict(key="uv", metric="uv", dir="max", unit="UV", levels=[
        (11, "severe", "Extreme UV (>= 11)"),
        (8, "warning", "Very high UV (>= 8)"),
        (6, "advisory", "High UV (>= 6)")]),
    dict(key="wind", metric="wind_speed", dir="max", unit="m/s", levels=[
        (24.5, "severe", "Storm-force wind (>= 24.5 m/s)"),
        (17.2, "warning", "Gale-force wind (>= 17.2 m/s)"),
        (10.8, "advisory", "Strong wind (>= 10.8 m/s)")]),
]


def compass(deg):
    names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    return names[int((float(deg) % 360) / 22.5 + 0.5) % 16]


def fmt_value(a):
    v, u = a["value"], a["unit"]
    if u == "prob":
        return f"{v * 100:.0f}%"
    if u == "m/s":
        return f"{v:.1f} m/s ({v * 3.6:.0f} km/h)"
    if u == "C":
        return f"{v:.0f} C"
    if u == "%":
        return f"{v:.0f}%"
    if u == "mm/h":
        return f"{v:.1f} mm/h"
    return f"{v:.0f}"


def local_time(ts):
    return pd.Timestamp(ts).tz_convert(PKT).strftime("%a %d %b, %I:%M %p")


def evaluate_rules(curve: pd.DataFrame) -> list:
    """curve: index = target_time (UTC), columns = metrics. Returns the highest-severity alert of every rule."""
    alerts = []
    for r in RULES:
        if r["metric"] not in curve.columns or curve[r["metric"]].dropna().empty:
            continue
        s = curve[r["metric"]].dropna()
        peak_t = s.idxmax() if r["dir"] == "max" else s.idxmin()
        v = float(s.max() if r["dir"] == "max" else s.min())
        for thr, sev, text in r["levels"]:
            if (v >= thr) if r["dir"] == "max" else (v <= thr):
                alerts.append(dict(
                    key=r["key"], metric=r["metric"], severity=sev, value=v, unit=r["unit"], peak_time=peak_t,
                    rule=text, signature=f"{r['key']}|{sev}|{pd.Timestamp(peak_t).tz_convert(PKT):%Y-%m-%d}"))
                break
    return sorted(alerts, key=lambda a: -SEV_ORDER[a["severity"]])


# ---------------------------------------------------------------- fallback text (if the LLM fails)
ADVICE = {
    "aqi": dict(
        public="Limit long outdoor exercise and keep windows closed if the air looks hazy.",
        sensitive="People with asthma, heart or lung disease, children and older adults should stay indoors and keep medication handy.",
        workers="Wear an N95 mask, take regular breaks in clean air and avoid heavy exertion outdoors."),
    "heat": dict(
        public="Drink plenty of water, avoid the midday sun and never leave children or pets in parked cars.",
        sensitive="Older adults, young children and people with chronic illness should stay in cool places and watch for heat exhaustion.",
        workers="Schedule hard work for early morning or evening, drink water every 15-20 minutes and rest in shade."),
    "cold": dict(
        public="Dress in warm layers and keep indoor heating safe and well ventilated.",
        sensitive="Older adults, infants and people with heart or breathing problems should avoid long exposure to the cold.",
        workers="Wear insulated clothing and gloves, and take warm-up breaks during outdoor work."),
    "heavy_rain": dict(
        public="Avoid flooded roads and underpasses, and allow extra travel time.",
        sensitive="Those with mobility problems should avoid travelling; keep emergency medicines and phone chargers ready.",
        workers="Secure tools and loose materials, avoid working near electrical lines and stay away from low-lying areas."),
    "rain_chance": dict(
        public="Carry an umbrella or raincoat and plan for slippery roads.",
        sensitive="Take care on wet surfaces to avoid falls, especially older adults.",
        workers="Keep electrical equipment covered and plan outdoor tasks around the showers."),
    "humid": dict(
        public="It will feel muggy; stay hydrated and ventilate your home.",
        sensitive="People with breathing problems may find it harder to cope; limit strenuous activity.",
        workers="Take more frequent breaks, because sweat will not cool the body as well."),
    "dry": dict(
        public="Drink water, use moisturiser and avoid dry, dusty areas.",
        sensitive="People with asthma or dry-eye problems may feel discomfort; keep inhalers and eye drops handy.",
        workers="Wear eye protection and a mask in dusty conditions, and drink water regularly."),
    "uv": dict(
        public="Use sunscreen, sunglasses and a hat, and seek shade around midday.",
        sensitive="Children, fair-skinned people and anyone on photosensitising medicine should avoid direct sun.",
        workers="Cover arms and neck, use SPF 30+ sunscreen and rest in shade during peak hours."),
    "wind": dict(
        public="Secure loose outdoor items and be careful when driving, especially high-sided vehicles and bikes.",
        sensitive="Dust may irritate people with asthma or allergies; stay indoors if possible.",
        workers="Avoid work at height and near cranes or scaffolding, and secure materials."),
}


def fallback_alert_text(a: dict) -> dict:
    adv = ADVICE[a["key"]]
    head = f"{a['severity'].upper()}: {a['rule']}. Expected {fmt_value(a)} around {local_time(a['peak_time'])} (PKT)."
    return dict(public=f"{head} {adv['public']}", sensitive=f"{head} {adv['sensitive']}",
                workers=f"{head} {adv['workers']}")
