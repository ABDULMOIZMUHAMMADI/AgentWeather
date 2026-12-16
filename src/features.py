"""Imputation + feature engineering + targets.

Imputation strategy (use this in the report):
  1. Reindex to get missing hours as NaN
  2. Rain (rain_mm_1h) NaN -> 0
  3. Other columns: time-based linear interpolation (gaps up to 6 hours)
  4. Trailing gap: forward fill (up to 6 hours)
  5. If NaN remains: the median of the column
  6. imputed_flag = 1 wherever a value was filled
"""
import numpy as np
import pandas as pd

RAW_COLS = [
    "temp_c", "humidity", "pressure", "wind_speed", "wind_deg",
    "rain_mm_1h", "aqi", "pm25", "pm10", "no2", "o3", "uv_index",
]

# target column -> the raw column that has to be shifted 24 hours ahead
TARGET_MAP = {
    "target_aqi": "aqi",
    "target_temp": "temp_c",
    "target_precip": "rain_mm_1h",
    "target_humidity": "humidity",
    "target_uv": "uv_index",
    "target_wind_speed": "wind_speed",
    "target_wind_deg": "wind_deg",
}
RAIN_THRESHOLD_MM = 0.1

# To keep the Hopsworks schema stable: these columns are int64, all others float64.
# (Otherwise a column that is sometimes int and sometimes double causes a "wrong type" error.)
INT_COLS = ["hour", "day", "month", "dayofweek", "imputed_flag"]


def enforce_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if c == "timestamp":
            continue
        df[c] = df[c].astype("int64") if c in INT_COLS else df[c].astype("float64")
    return df


def impute(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").set_index("timestamp")

    full_index = pd.date_range(df.index.min(), df.index.max(), freq="h", tz="UTC", name="timestamp")
    df = df.reindex(full_index)

    for c in RAW_COLS:
        if c not in df.columns:
            df[c] = np.nan

    missing = df[RAW_COLS].isna().any(axis=1).astype(int).values
    prev = df["imputed_flag"].fillna(0).astype(int).values if "imputed_flag" in df.columns else 0
    df["imputed_flag"] = prev | missing

    df["rain_mm_1h"] = df["rain_mm_1h"].fillna(0.0)
    others = [c for c in RAW_COLS if c != "rain_mm_1h"]
    df[others] = df[others].interpolate(method="time", limit=6, limit_area="inside")
    df[others] = df[others].ffill(limit=6)
    for c in others:
        df[c] = df[c].fillna(df[c].median())
    return df


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    df = impute(raw)

    # time-based
    df["hour"] = df.index.hour
    df["day"] = df.index.day
    df["month"] = df.index.month
    df["dayofweek"] = df.index.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)

    # rolling averages
    df["aqi_roll_6h"] = df["aqi"].rolling(6, min_periods=1).mean()
    df["aqi_roll_24h"] = df["aqi"].rolling(24, min_periods=1).mean()
    df["temp_roll_6h"] = df["temp_c"].rolling(6, min_periods=1).mean()
    df["temp_roll_24h"] = df["temp_c"].rolling(24, min_periods=1).mean()
    df["humidity_roll_24h"] = df["humidity"].rolling(24, min_periods=1).mean()
    df["wind_roll_6h"] = df["wind_speed"].rolling(6, min_periods=1).mean()
    df["rain_sum_24h"] = df["rain_mm_1h"].rolling(24, min_periods=1).sum()

    # rate of change
    df["aqi_diff_1h"] = df["aqi"].diff(1)
    df["aqi_diff_3h"] = df["aqi"].diff(3)
    df["temp_diff_1h"] = df["temp_c"].diff(1)
    df["temp_diff_3h"] = df["temp_c"].diff(3)
    df["pressure_diff_3h"] = df["pressure"].diff(3)

    # lag (same time on the previous day)
    df["aqi_lag_24h"] = df["aqi"].shift(24)
    df["temp_lag_24h"] = df["temp_c"].shift(24)

    diff_lag_cols = [
        "aqi_diff_1h", "aqi_diff_3h", "temp_diff_1h", "temp_diff_3h",
        "pressure_diff_3h", "aqi_lag_24h", "temp_lag_24h",
    ]
    df[diff_lag_cols] = df[diff_lag_cols].bfill().fillna(0)

    # targets: the value 24 hours ahead (the target of the newest 24 rows stays NaN)
    for tgt, src in TARGET_MAP.items():
        df[tgt] = df[src].shift(-24)
    rain_next = df["rain_mm_1h"].shift(-24)
    df["target_rain"] = (rain_next > RAIN_THRESHOLD_MM).astype(float).where(rain_next.notna())

    df = enforce_dtypes(df)
    return df.reset_index()