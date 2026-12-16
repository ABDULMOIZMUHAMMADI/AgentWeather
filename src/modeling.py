"""Model building blocks for AgentWeather.

This file contains: the list of targets, the metrics, 5 kinds of predictors
(naive, Ridge, Random Forest, SARIMAX, LSTM) and the code to save/load them.
The training script (training.py) and later the Forecast Agent both use it.

Every metric's target is the value 24 hours ahead (built with shift(-24) in features.py).
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import RAW_COLS

HORIZON = 24   # 24 hours ahead
SEQ_LEN = 24   # the LSTM looks at the previous 24 hours
RAIN_THRESHOLD_MM = 0.1

ENGINEERED = [
    "imputed_flag", "hour", "day", "month", "dayofweek", "hour_sin", "hour_cos",
    "aqi_roll_6h", "aqi_roll_24h", "temp_roll_6h", "temp_roll_24h", "humidity_roll_24h",
    "wind_roll_6h", "rain_sum_24h", "aqi_diff_1h", "aqi_diff_3h", "temp_diff_1h",
    "temp_diff_3h", "pressure_diff_3h", "aqi_lag_24h", "temp_lag_24h",
]
# wind_deg is circular (359 and 1 degree are close), so sin/cos are features too
FEATURES = RAW_COLS + ["wind_sin", "wind_cos"] + ENGINEERED

# kind: reg = number, prob = rain probability (0-1), circ = wind direction (degrees)
TARGETS = {
    "aqi":        dict(target="target_aqi",        raw="aqi",        kind="reg",  lo=0.0, hi=500.0, sarimax=True),
    "temp":       dict(target="target_temp",       raw="temp_c",     kind="reg",  lo=-20.0, hi=60.0, sarimax=True),
    "precip":     dict(target="target_precip",     raw="rain_mm_1h", kind="reg",  lo=0.0, hi=None,  sarimax=False),
    "rain":       dict(target="target_rain",       raw="rain_mm_1h", kind="prob", lo=0.0, hi=1.0,   sarimax=False),
    "humidity":   dict(target="target_humidity",   raw="humidity",   kind="reg",  lo=0.0, hi=100.0, sarimax=True),
    "uv":         dict(target="target_uv",         raw="uv_index",   kind="reg",  lo=0.0, hi=20.0,  sarimax=True),
    "wind_speed": dict(target="target_wind_speed", raw="wind_speed", kind="reg",  lo=0.0, hi=None,  sarimax=True),
    "wind_deg":   dict(target="target_wind_deg",   raw="wind_deg",   kind="circ", lo=None, hi=None, sarimax=False),
}
LSTM_OUTPUTS = ["aqi", "temp", "precip", "rain", "humidity", "uv", "wind_speed", "wind_sin", "wind_cos"]


# ------------------------------------------------------------------ data helpers
def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Sort, and build the wind sin/cos features."""
    df = df.sort_values("timestamp").reset_index(drop=True).copy()
    rad = np.deg2rad(df["wind_deg"].astype(float))
    df["wind_sin"], df["wind_cos"] = np.sin(rad), np.cos(rad)
    for c in FEATURES:
        df[c] = df[c].astype("float64")
    return df


def angdiff(a, b):
    """Difference between two angles (the difference between 359 and 1 is 2)."""
    return (np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0


def clip(name, p):
    cfg = TARGETS[name]
    if cfg["kind"] == "circ":
        return np.asarray(p) % 360.0
    return np.clip(p, cfg["lo"], cfg["hi"] if cfg["hi"] is not None else np.inf)


def evaluate(name, y_true, y_pred) -> dict:
    """RMSE, MAE, R2 (circular error for wind direction; no R2)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if TARGETS[name]["kind"] == "circ":
        err = angdiff(y_pred, y_true)
        return dict(rmse=float(np.sqrt(np.mean(err ** 2))), mae=float(np.mean(np.abs(err))), r2=float("nan"))
    err = y_pred - y_true
    sst = float(np.sum((y_true - y_true.mean()) ** 2))
    out = dict(
        rmse=float(np.sqrt(np.mean(err ** 2))),
        mae=float(np.mean(np.abs(err))),
        r2=float(1 - np.sum(err ** 2) / sst) if sst > 0 else float("nan"),
    )
    if TARGETS[name]["kind"] == "prob" and 0 < y_true.sum() < len(y_true):
        from sklearn.metrics import roc_auc_score
        out["roc_auc"] = float(roc_auc_score(y_true, y_pred))
    return out


def base_for(df, name):
    """The current value (naive baseline). Models learn target - base (the CHANGE) and then add the base back.
    So the model starts from naive and can also pick up the trend (e.g. nights getting cooler)."""
    cfg = TARGETS[name]
    if cfg["kind"] == "circ":
        return {"sin": df["wind_sin"].values, "cos": df["wind_cos"].values}
    v = df[cfg["raw"]].values.astype(float)
    return {"y": (v > RAIN_THRESHOLD_MM).astype(float) if cfg["kind"] == "prob" else v}


def lstm_base_matrix(df: pd.DataFrame) -> np.ndarray:
    cols = []
    for n in LSTM_OUTPUTS:
        if n == "wind_sin":
            cols.append(df["wind_sin"].values)
        elif n == "wind_cos":
            cols.append(df["wind_cos"].values)
        else:
            cols.append(base_for(df, n)["y"])
    return np.column_stack(cols).astype("float64")


def lstm_target_matrix(df: pd.DataFrame) -> np.ndarray:
    """LSTM target: (value 24 hours later) - (current value)."""
    cols = []
    for n in LSTM_OUTPUTS:
        if n == "wind_sin":
            cols.append(np.sin(np.deg2rad(df["target_wind_deg"].values)))
        elif n == "wind_cos":
            cols.append(np.cos(np.deg2rad(df["target_wind_deg"].values)))
        else:
            cols.append(df[TARGETS[n]["target"]].values)
    return np.column_stack(cols).astype("float64") - lstm_base_matrix(df)


def _sk_targets(df, name):
    """Ridge/RF target: change = target - current value."""
    cfg, base = TARGETS[name], base_for(df, name)
    if cfg["kind"] == "circ":
        rad = np.deg2rad(df[cfg["target"]].values)
        return {"sin": np.sin(rad) - base["sin"], "cos": np.cos(rad) - base["cos"]}
    return {"y": df[cfg["target"]].values - base["y"]}


# ------------------------------------------------------------------ predictors
class Predictor:
    """predict(df, idx): prediction 24 hours ahead for the rows of df at idx."""
    family = "base"

    def predict(self, df, idx):
        raise NotImplementedError

    def save(self, folder):
        pass


class NaivePredictor(Predictor):
    """Baseline: the value from 24 hours ago (estimate of target(t+24) = value(t))."""
    family = "naive"

    def __init__(self, name):
        self.name = name

    def predict(self, df, idx):
        cfg = TARGETS[self.name]
        v = df[cfg["raw"]].values[idx].astype(float)
        if cfg["kind"] == "prob":
            return (v > RAIN_THRESHOLD_MM).astype(float)
        return v


class SkPredictor(Predictor):
    """Ridge ya Random Forest."""

    def __init__(self, name, family, models):
        self.name, self.family, self.models = name, family, models

    def predict(self, df, idx):
        X, base = df.iloc[idx][FEATURES], base_for(df, self.name)
        idx = np.asarray(idx)
        if TARGETS[self.name]["kind"] == "circ":
            s = self.models["sin"].predict(X) + base["sin"][idx]
            c = self.models["cos"].predict(X) + base["cos"][idx]
            return clip(self.name, np.rad2deg(np.arctan2(s, c)))
        return clip(self.name, self.models["y"].predict(X) + base["y"][idx])

    def save(self, folder):
        joblib.dump(self.models, Path(folder) / "model.joblib")


class SarimaxPredictor(Predictor):
    """SARIMAX only looks at the history of its own metric. Rolling forecast: at every origin
    results.extend() adds the new hour (no refit), then it forecasts 24 steps."""
    family = "sarimax"

    def __init__(self, name, order, seasonal_order, params):
        self.name, self.order, self.seasonal_order = name, tuple(order), tuple(seasonal_order)
        self.params = np.asarray(params, float)

    def _model(self, series):
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        return SARIMAX(series, order=self.order, seasonal_order=self.seasonal_order,
                       enforce_stationarity=False, enforce_invertibility=False)

    def predict(self, df, idx):
        series = df[TARGETS[self.name]["raw"]].values.astype(float)
        idx = np.sort(np.asarray(idx))
        want, out = set(idx.tolist()), {}
        res = self._model(series[: idx[0] + 1]).smooth(self.params)
        for p in range(int(idx[0]), int(idx[-1]) + 1):
            if p > idx[0]:
                res = res.extend(series[p: p + 1])
            if p in want:
                out[p] = float(np.asarray(res.forecast(HORIZON))[-1])
        return clip(self.name, np.array([out[p] for p in idx]))

    def save(self, folder):
        Path(folder, "sarimax.json").write_text(json.dumps(dict(
            order=list(self.order), seasonal_order=list(self.seasonal_order), params=self.params.tolist())))


class LstmShared:
    """One LSTM for all targets (multi-output)."""

    def __init__(self, model, mu, sd, ymu, ysd, best_epochs):
        self.model, self.mu, self.sd, self.ymu, self.ysd, self.best_epochs = model, mu, sd, ymu, ysd, best_epochs

    def windows(self, df, rows):
        X = (df[FEATURES].values.astype("float32") - self.mu) / self.sd
        base = np.clip(np.asarray(rows)[:, None] + np.arange(-SEQ_LEN + 1, 1)[None, :], 0, None)
        return X[base]

    def predict_all(self, df, idx):
        idx = np.asarray(idx)
        z = self.model.predict(self.windows(df, idx), verbose=0) * self.ysd + self.ymu + lstm_base_matrix(df)[idx]
        out = {n: z[:, i] for i, n in enumerate(LSTM_OUTPUTS)}
        res = {n: clip(n, out[n]) for n in TARGETS if n != "wind_deg"}
        res["wind_deg"] = clip("wind_deg", np.rad2deg(np.arctan2(out["wind_sin"], out["wind_cos"])))
        return res

    def save(self, folder):
        self.model.save(str(Path(folder) / "lstm.keras"))
        Path(folder, "lstm_meta.json").write_text(json.dumps(dict(
            mu=self.mu.tolist(), sd=self.sd.tolist(), ymu=self.ymu.tolist(), ysd=self.ysd.tolist(),
            best_epochs=self.best_epochs)))


class LstmPredictor(Predictor):
    family = "lstm"

    def __init__(self, name, shared):
        self.name, self.shared = name, shared

    def predict(self, df, idx):
        return self.shared.predict_all(df, np.asarray(idx))[self.name]

    def save(self, folder):
        self.shared.save(folder)


# ------------------------------------------------------------------ fitting
def fit_naive(name):
    return NaivePredictor(name)


def fit_ridge(df, tr, name):
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    X, models = df.iloc[tr][FEATURES], {}
    for k, y in _sk_targets(df, name).items():
        pipe = Pipeline([("sc", StandardScaler()), ("m", Ridge())])
        gs = GridSearchCV(pipe, {"m__alpha": [0.01, 0.1, 1, 10, 100, 1000]}, cv=TimeSeriesSplit(4),
                          scoring="neg_root_mean_squared_error")
        gs.fit(X, y[tr])
        models[k] = gs.best_estimator_
    return SkPredictor(name, "ridge", models)


def fit_rf(df, tr, name):
    from sklearn.ensemble import RandomForestRegressor
    X, models = df.iloc[tr][FEATURES], {}
    for k, y in _sk_targets(df, name).items():
        m = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.5,
                                  n_jobs=-1, random_state=42)
        models[k] = m.fit(X, y[tr])
    return SkPredictor(name, "rf", models)


SARIMAX_ORDER, SARIMAX_SEASONAL = (2, 0, 0), (1, 1, 0, 24)   # daily seasonality (24 hours)


def fit_sarimax(df, name, end_pos):
    """end_pos: fit on the history up to that row (inclusive)."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    series = df[TARGETS[name]["raw"]].values.astype(float)[: end_pos + 1]
    res = SARIMAX(series, order=SARIMAX_ORDER, seasonal_order=SARIMAX_SEASONAL,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=60)
    return SarimaxPredictor(name, SARIMAX_ORDER, SARIMAX_SEASONAL, res.params)


def fit_lstm(df, tr, epochs=None):
    """epochs=None: find the best epoch with early stopping. epochs=N: exactly N epochs, no validation (for the refit)."""
    import os
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    tr = np.asarray(tr)
    F = df[FEATURES].values.astype("float32")
    mu, sd = F[tr].mean(0), F[tr].std(0)
    sd[sd < 1e-6] = 1.0
    Y = lstm_target_matrix(df)
    ymu, ysd = np.nanmean(Y[tr], 0), np.nanstd(Y[tr], 0)
    ysd[ysd < 1e-6] = 1.0
    shared = LstmShared(None, mu, sd, ymu, ysd, epochs or 0)

    rows = tr[tr >= SEQ_LEN - 1]                      # only rows that have a full 24-hour window
    Xw, Yw = shared.windows(df, rows), ((Y - ymu) / ysd)[rows].astype("float32")

    model = tf.keras.Sequential([
        tf.keras.layers.Input((SEQ_LEN, len(FEATURES))),
        tf.keras.layers.LSTM(64),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(len(LSTM_OUTPUTS)),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse")
    if epochs is None:
        cut = int(len(rows) * 0.85)
        es = tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
        hist = model.fit(Xw[:cut], Yw[:cut], validation_data=(Xw[cut + HORIZON:], Yw[cut + HORIZON:]),
                         epochs=80, batch_size=64, callbacks=[es], verbose=0)
        shared.best_epochs = int(np.argmin(hist.history["val_loss"])) + 1
    else:
        model.fit(Xw, Yw, epochs=epochs, batch_size=64, verbose=0)
    shared.model = model
    return shared


# ------------------------------------------------------------------ save / load
def save_artifact(pred: Predictor, folder, meta: dict):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pred.save(folder)
    meta = dict(meta, family=pred.family, target_name=pred.name if hasattr(pred, "name") else None,
                features=FEATURES, horizon_hours=HORIZON, seq_len=SEQ_LEN)
    (folder / "meta.json").write_text(json.dumps(meta, indent=2, default=str))


def load_artifact(folder) -> Predictor:
    """The Forecast Agent picks the best model from here."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    name, fam = meta["target_name"], meta["family"]
    if fam == "naive":
        return NaivePredictor(name)
    if fam in ("ridge", "rf"):
        return SkPredictor(name, fam, joblib.load(folder / "model.joblib"))
    if fam == "sarimax":
        d = json.loads((folder / "sarimax.json").read_text())
        return SarimaxPredictor(name, d["order"], d["seasonal_order"], d["params"])
    if fam == "lstm":
        import tensorflow as tf
        m = json.loads((folder / "lstm_meta.json").read_text())
        shared = LstmShared(tf.keras.models.load_model(folder / "lstm.keras"), np.array(m["mu"], "float32"),
                            np.array(m["sd"], "float32"), np.array(m["ymu"]), np.array(m["ysd"]), m["best_epochs"])
        return LstmPredictor(name, shared)
    raise ValueError(f"unknown family {fam}")
