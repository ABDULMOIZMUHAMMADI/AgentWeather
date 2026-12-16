"""Day 3: EDA - a separate analysis for every metric.

How to run:  python src/eda.py

Output (in the `eda_output/` folder at the repo root):
  - <metric>.png          : 4 plots per metric (trend, distribution, daily pattern, autocorrelation)
  - correlation.png       : correlation of all raw features
  - summary.csv           : stats per metric, stationarity (ADF) and naive-baseline scores
  - data_snapshot.csv     : a copy of the data read from Hopsworks

These plots are used in the dashboard (EDA tab) and in the report.
"""
from pathlib import Path

import warnings

import matplotlib

warnings.filterwarnings("ignore", category=FutureWarning)
matplotlib.use("Agg")  # only save files, do not open a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf, adfuller

from utils import get_fg, get_fs

OUT = Path(__file__).resolve().parent.parent / "eda_output"
OUT.mkdir(exist_ok=True)
LOCAL_UTC_OFFSET = 5  # Karachi = UTC+5

# name -> (raw column, target column, unit)
METRICS = {
    "AQI": ("aqi", "target_aqi", "US AQI"),
    "Temperature": ("temp_c", "target_temp", "°C"),
    "Precipitation": ("rain_mm_1h", "target_precip", "mm/h"),
    "Humidity": ("humidity", "target_humidity", "%"),
    "UV Index": ("uv_index", "target_uv", "index"),
    "Wind speed": ("wind_speed", "target_wind_speed", "m/s"),
    "Wind direction": ("wind_deg", "target_wind_deg", "degrees"),
}


def load() -> pd.DataFrame:
    fg = get_fg(get_fs())
    df = fg.read()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df["local_hour"] = (df["timestamp"] + pd.Timedelta(hours=LOCAL_UTC_OFFSET)).dt.hour
    df.to_csv(OUT / "data_snapshot.csv", index=False)
    return df


def angular_diff(a, b):
    """For wind direction: the difference between 359 and 1 degrees is 2, not 358."""
    return (a - b + 180) % 360 - 180


def naive_baseline(df, col, tgt):
    """Naive baseline: the value at the same time yesterday = today's forecast.
    The target of row t = value at t+24h, and the naive prediction = value at t."""
    m = df[tgt].notna() & df[col].notna()
    y_true, y_pred = df.loc[m, tgt].values, df.loc[m, col].values
    if col == "wind_deg":
        err = angular_diff(y_pred, y_true)
        return float(np.sqrt(np.mean(err**2))), float(np.mean(np.abs(err))), np.nan
    err = y_pred - y_true
    sst = np.sum((y_true - y_true.mean()) ** 2)
    r2 = 1 - np.sum(err**2) / sst if sst > 0 else np.nan
    return float(np.sqrt(np.mean(err**2))), float(np.mean(np.abs(err))), float(r2)


def hourly_profile(df, col):
    g = df.groupby("local_hour")[col]
    if col == "wind_deg":  # circular mean
        rad = np.deg2rad(df[col])
        tmp = pd.DataFrame({"h": df["local_hour"], "s": np.sin(rad), "c": np.cos(rad)}).groupby("h").mean()
        return (np.rad2deg(np.arctan2(tmp["s"], tmp["c"])) % 360), None
    return g.mean(), g.std()


def eda_metric(df, name, col, tgt, unit):
    s = df.set_index("timestamp")[col]
    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(f"{name} ({unit}) - EDA", fontsize=15, fontweight="bold")

    # 1) trend
    ax[0, 0].plot(s.index, s.values, lw=0.5, alpha=0.6, label="hourly")
    if col != "wind_deg":
        ax[0, 0].plot(s.index, s.rolling(24).mean(), lw=1.6, color="C3", label="24h average")
    ax[0, 0].set_title("Trend over time")
    ax[0, 0].legend()
    ax[0, 0].tick_params(axis="x", rotation=30)

    # 2) distribution
    ax[0, 1].hist(s.dropna(), bins=40, color="C2", edgecolor="white")
    ax[0, 1].set_title("Distribution")
    ax[0, 1].set_xlabel(unit)

    # 3) daily pattern (Karachi local time)
    mean, std = hourly_profile(df, col)
    ax[1, 0].plot(mean.index, mean.values, marker="o", color="C1")
    if std is not None:
        ax[1, 0].fill_between(mean.index, mean - std, mean + std, alpha=0.2, color="C1")
    ax[1, 0].set_title("Average by hour of day (Karachi time)")
    ax[1, 0].set_xlabel("hour")
    ax[1, 0].set_xticks(range(0, 24, 3))

    # 4) autocorrelation (72 hours) - a peak at 24h = daily seasonality
    x = np.sin(np.deg2rad(s)) if col == "wind_deg" else s
    x = x.dropna()
    vals = acf(x, nlags=72, fft=True)
    ax[1, 1].bar(range(len(vals)), vals, color="C4")
    ax[1, 1].axvline(24, color="red", ls="--", lw=1)
    ax[1, 1].set_title("Autocorrelation (red line = 24h)")
    ax[1, 1].set_xlabel("lag (hours)")

    fig.tight_layout()
    fig.savefig(OUT / f"{name.lower().replace(' ', '_')}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    adf_p = adfuller(x, autolag="AIC")[1]
    rmse, mae, r2 = naive_baseline(df, col, tgt)
    d = s.describe()
    return {
        "metric": name, "unit": unit, "count": int(d["count"]), "mean": d["mean"], "std": d["std"],
        "min": d["min"], "p25": d["25%"], "median": d["50%"], "p75": d["75%"], "max": d["max"],
        "adf_pvalue": adf_p, "stationary(p<0.05)": bool(adf_p < 0.05),
        "naive_rmse": rmse, "naive_mae": mae, "naive_r2": r2,
    }


def correlation_plot(df):
    cols = ["temp_c", "humidity", "pressure", "wind_speed", "rain_mm_1h",
            "aqi", "pm25", "pm10", "no2", "o3", "uv_index"]
    corr = df[cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im)
    ax.set_title("Correlation between raw features")
    fig.tight_layout()
    fig.savefig(OUT / "correlation.png", dpi=120)
    plt.close(fig)


def main():
    df = load()
    print(f"Rows: {len(df)} | {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Imputed rows: {int(df['imputed_flag'].sum())} ({df['imputed_flag'].mean():.1%})")

    rows = [eda_metric(df, n, c, t, u) for n, (c, t, u) in METRICS.items()]
    correlation_plot(df)

    summary = pd.DataFrame(rows).round(3)
    summary.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n=== Summary ===")
    print(summary.to_string(index=False))

    # rain probability: binary target (rain_mm > 0.1)
    rain = df["target_rain"].dropna()
    print(f"\nRaining hours (>0.1 mm): {rain.mean():.1%} of all hours  -> rain probability class imbalance")

    # how often each hazard level occurs, to design the alert rules
    print("\n=== Hazard frequency (for the Alert Agent thresholds) ===")
    checks = {
        "AQI > 100 (unhealthy for sensitive)": df["aqi"] > 100,
        "AQI > 150 (unhealthy)": df["aqi"] > 150,
        "Temp > 35 C": df["temp_c"] > 35,
        "Temp < 10 C": df["temp_c"] < 10,
        "Humidity > 85 %": df["humidity"] > 85,
        "UV >= 8": df["uv_index"] >= 8,
        "Wind > 10 m/s": df["wind_speed"] > 10,
        "Rain > 2.5 mm/h": df["rain_mm_1h"] > 2.5,
    }
    for label, mask in checks.items():
        print(f"{label:40s} {mask.mean():6.1%}")

    print(f"\nDone. Plots and summary.csv are in this folder: {OUT}")


if __name__ == "__main__":
    main()