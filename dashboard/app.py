"""AgentWeather dashboard (Streamlit): simple, modern look.

How to run (on your laptop):   streamlit run dashboard/app.py
Deploy: Streamlit Community Cloud -> main file `dashboard/app.py`, add HOPSWORKS_API_KEY to the Secrets.

The first page (Today) is for normal users: a one-line summary, 5 coloured cards, alerts, a short report.
The technical parts (agents, EDA, models, SHAP, drift) are in the "For reviewers" tab.
Data: Hopsworks Feature Store; without HOPSWORKS_API_KEY it shows local demo data (local_store/).
"""
import html
import os
import sys
import traceback
from functools import wraps
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

st.set_page_config(page_title="AgentWeather | Karachi", page_icon="🌤️", layout="wide")

try:   # Streamlit Cloud secrets -> environment
    for _k in ("HOPSWORKS_API_KEY",):
        if _k in st.secrets:
            os.environ[_k] = st.secrets[_k]
except Exception:
    pass

from alert_rules import PKT, compass, local_time  # noqa: E402
from store import get_store  # noqa: E402

SEV_ICON = {"severe": "🔴", "warning": "🟠", "advisory": "🟡"}
GREEN = ("Good", "#e8f5e9", "#2e7d32")
YELLOW = ("Careful", "#fff8e1", "#b7791f")
RED = ("High", "#ffebee", "#c62828")

# ------------------------------------------------------------------ look and feel
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1200px;}
#MainMenu, footer {visibility: hidden;}
html, body, [class*="css"] {font-family: "Inter","Segoe UI",system-ui,-apple-system,sans-serif;}
.aw-hero {background: linear-gradient(135deg,#1e3a8a 0%,#2563eb 55%,#38bdf8 100%); color:#fff;
  padding: 26px 30px; border-radius: 20px; margin-bottom: 18px; box-shadow: 0 6px 20px rgba(37,99,235,.25);}
.aw-hero .small {opacity:.85; font-size: 0.95rem; letter-spacing:.3px;}
.aw-hero .big {font-size: 1.65rem; font-weight: 700; line-height: 1.3; margin-top: 6px;}
.aw-card {border-radius: 18px; padding: 18px 18px 14px 18px; margin-bottom: 12px; color:#1f2937;
  box-shadow: 0 2px 10px rgba(0,0,0,.08); min-height: 168px;}
.aw-card .ico {font-size: 1.9rem;}
.aw-card .lab {font-size: .95rem; font-weight: 600; opacity:.85; margin-top: 2px;}
.aw-card .val {font-size: 1.75rem; white-space: nowrap; font-weight: 800; line-height: 1.15; margin: 2px 0;}
.aw-card .chip {display:inline-block; color:#fff; font-size:.8rem; font-weight:700; padding:2px 10px;
  border-radius: 999px; margin-bottom: 6px;}
.aw-card .sub {font-size: .85rem; opacity:.8;}
.aw-legend {font-size:.85rem; opacity:.75; margin: 2px 0 14px 0;}
.stTabs [data-baseweb="tab"] {font-size: 1.05rem; padding: 10px 18px;}
</style>
""", unsafe_allow_html=True)


def safe(fn):
    """If anything goes wrong in a section, show a gentle message instead of an error."""
    @wraps(fn)
    def inner(*a, **k):
        try:
            return fn(*a, **k)
        except Exception:
            traceback.print_exc()
            if os.environ.get("AW_DEBUG"):
                raise
            st.info("This section is not available right now. Please press 'Refresh' in the sidebar.")
    return inner


# ------------------------------------------------------------------ data helpers
@st.cache_resource(show_spinner="Connecting to the data store ...")
def store():
    return get_store()


@st.cache_data(ttl=300, show_spinner=False)
def _log(name: str) -> pd.DataFrame:
    try:
        d = store().read_log(name, strict=True)   # raises on a network error, so the result is not cached
    except TypeError:
        d = store().read_log(name)
    return d if isinstance(d, pd.DataFrame) else pd.DataFrame()


FAILED = []


def log(name: str) -> pd.DataFrame:
    try:
        return _log(name)
    except Exception:
        FAILED.append(name)
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def features(since):
    return store().features(since=since)


def pkt(ts):
    return pd.to_datetime(ts, utc=True).dt.tz_convert(PKT).dt.tz_localize(None)


def lt(ts) -> str:
    try:
        return local_time(ts)
    except Exception:
        return ""


def has(df, *cols) -> bool:
    return isinstance(df, pd.DataFrame) and len(df) > 0 and all(c in df.columns for c in cols)


def aqi_category(v):
    return ("Good" if v <= 50 else "Moderate" if v <= 100 else "Unhealthy for sensitive groups" if v <= 150
            else "Unhealthy" if v <= 200 else "Very unhealthy" if v <= 300 else "Hazardous")


def build_curve(ledger):
    """Forecast for the next 24 hours: the newest 24 origin rows, the latest model for every origin."""
    if not has(ledger, "run_time", "origin_time", "target_time", "metric", "forecast"):
        return None
    l = ledger.sort_values("run_time").drop_duplicates(["origin_time", "metric"], keep="last")
    cur = l[l["origin_time"] > l["origin_time"].max() - pd.Timedelta(hours=24)]
    if cur.empty:
        return None
    return cur.pivot(index="target_time", columns="metric", values="forecast").sort_index()


def series(curve, name, scale=1.0):
    if curve is None or name not in curve.columns:
        return None
    s = curve[name].dropna() * scale
    return s if len(s) else None


# ------------------------------------------------------------------ chart
def chart(title, obs, fc, unit, color="#2563eb", points=False, height=270, ydomain=None):
    if fc is None or len(fc) == 0:
        return
    parts = []
    if obs is not None and len(obs):
        parts.append(pd.DataFrame({"time": obs.index, "value": obs.values, "series": "Past (observed)"}))
    parts.append(pd.DataFrame({"time": fc.index, "value": fc.values, "series": "Next 24h (forecast)"}))
    d = pd.concat(parts)
    d["time"] = pkt(d["time"])
    mark = alt.Chart(d).mark_point(size=34, filled=True) if points else alt.Chart(d).mark_line(strokeWidth=2.6)
    base = mark.encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%a %H:%M", labelOverlap=True, grid=False)),
        y=alt.Y("value:Q", title=unit, scale=alt.Scale(domain=ydomain) if ydomain else alt.Scale(zero=False)),
        color=alt.Color("series:N", scale=alt.Scale(domain=["Past (observed)", "Next 24h (forecast)"],
                                                     range=["#9ca3af", color]),
                        legend=alt.Legend(orient="top", title=None, symbolType="stroke")),
        strokeDash=alt.condition(alt.datum.series == "Past (observed)", alt.value([1, 0]), alt.value([5, 3])),
        tooltip=["time:T", "series:N", alt.Tooltip("value:Q", format=".1f")])
    st.altair_chart(base.properties(title=title, height=height), width="stretch")


# ------------------------------------------------------------------ simple words + colours
def lvl_temp(t):
    return (("Cool", *GREEN[1:]) if t < 20 else ("Pleasant", *GREEN[1:]) if t < 30 else
            ("Warm", *YELLOW[1:]) if t < 36 else ("Hot", *RED[1:]))


def lvl_aqi(a):
    return (("Good", *GREEN[1:]) if a <= 50 else ("Moderate", *YELLOW[1:]) if a <= 100 else
            ("Unhealthy", *RED[1:]))


def lvl_rain(p):
    return (("Unlikely", *GREEN[1:]) if p < 20 else ("Possible", *YELLOW[1:]) if p < 50 else ("Likely", *RED[1:]))


def lvl_uv(u):
    return (("Low", *GREEN[1:]) if u < 3 else ("Moderate", *YELLOW[1:]) if u < 6 else
            ("High", *RED[1:]) if u < 8 else ("Very high", *RED[1:]))


def lvl_wind(w):
    return (("Calm", *GREEN[1:]) if w < 20 else ("Breezy", *YELLOW[1:]) if w < 40 else ("Strong", *RED[1:]))


def card(col, icon, label, value, level, sub):
    word, bg, fg = level
    col.markdown(
        f'<div class="aw-card" style="background:{bg};border-left:7px solid {fg}">'
        f'<div class="ico">{icon}</div><div class="lab">{html.escape(label)}</div>'
        f'<div class="val">{html.escape(value)}</div>'
        f'<span class="chip" style="background:{fg}">{html.escape(word)}</span>'
        f'<div class="sub">{html.escape(sub)}</div></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ load data
ledger, alerts, reports = log("forecast_ledger"), log("alerts"), log("weather_reports")
calls, fails, drift = log("agent_call_log"), log("failure_log"), log("drift_log")
try:
    curve = build_curve(ledger)
except Exception:
    traceback.print_exc()
    curve = None

with st.sidebar:
    st.markdown("### About")
    try:
        kind = store().kind
    except Exception:
        kind = ""
    st.write("🟢 Live data (Hopsworks)" if kind == "hopsworks" else "🟡 Demo data (no Hopsworks key)")
    if st.button("🔄 Refresh now"):
        st.cache_data.clear()
        st.rerun()
    if has(ledger, "run_time"):
        st.caption(f"Last update: {lt(ledger['run_time'].max())} PKT")
    st.caption("Updated every hour by GitHub Actions. Forecasts are made by 4 AI agents (LangGraph).")

obs = None
if curve is not None:
    try:
        obs = features((curve.index.min() - pd.Timedelta(hours=72)).to_pydatetime()).set_index("timestamp")
        obs = obs[obs.index <= curve.index.min()]
    except Exception:
        traceback.print_exc()
        obs = None


def ob(col, scale=1.0):
    return obs[col] * scale if obs is not None and col in obs.columns and len(obs) else None


# ------------------------------------------------------------------ header
st.markdown("# 🌤️ AgentWeather")
st.caption("Karachi weather and air quality: the next 24 hours, in plain words.")

tab_today, tab_charts, tab_rev = st.tabs(["🏠 Today", "📈 Charts", "🛠️ For reviewers"])


# ================================================================== TODAY
@safe
def page_today():
    if curve is None:
        if FAILED:
            st.warning("Could not reach the data server just now (slow network). Please press 'Refresh now' in the sidebar.")
        else:
            st.info("The forecast is not ready yet. Please check back in a little while.")
        return

    temp, aqi, rain = series(curve, "temp"), series(curve, "aqi"), series(curve, "rain")
    uv, wind = series(curve, "uv"), series(curve, "wind_speed", 3.6)
    hum, precip = series(curve, "humidity"), series(curve, "precip")

    # --- one-line summary
    bits = []
    if temp is not None:
        t = float(temp.max())
        bits.append(f"{lvl_temp(t)[0].lower()} (up to {t:.0f}°C)")
    if aqi is not None:
        bits.append(f"air quality {aqi_category(float(aqi.max())).lower()}")
    if rain is not None:
        p = float(rain.max()) * 100
        bits.append("rain is likely" if p >= 50 else "a chance of rain" if p >= 20 else "no rain expected")
    line = ", ".join(bits) if bits else "forecast is ready"
    upd = lt(ledger["run_time"].max()) if has(ledger, "run_time") else ""
    st.markdown(f'<div class="aw-hero"><div class="small">KARACHI · NEXT 24 HOURS</div>'
                f'<div class="big">{html.escape(line[0].upper() + line[1:])}.</div>'
                f'<div class="small" style="margin-top:8px">Updated {html.escape(upd)} PKT</div></div>',
                unsafe_allow_html=True)

    # --- alerts (simple)
    if has(alerts, "time", "severity", "rule"):
        act = alerts[alerts["time"] >= alerts["time"].max() - pd.Timedelta(hours=24)]
        act = act.sort_values("time", ascending=False)
        if "signature" in act.columns:
            act = act.drop_duplicates("signature")
        for a in act.head(3).itertuples():
            sev = str(getattr(a, "severity", "advisory"))
            box = {"severe": st.error, "warning": st.warning}.get(sev, st.info)
            peak = lt(getattr(a, "peak_time", None)) if getattr(a, "peak_time", None) is not None else ""
            box(f"{SEV_ICON.get(sev, '🟡')} **{sev.upper()}: {a.rule}.** " + (f"Worst around {peak} PKT." if peak else ""))
            with st.expander("What should I do?"):
                st.markdown(f"**Everyone:** {getattr(a, 'public', '')}\n\n"
                            f"**Children, elderly, asthma or heart conditions:** {getattr(a, 'sensitive', '')}\n\n"
                            f"**Outdoor workers:** {getattr(a, 'workers', '')}")
    else:
        st.success("✅ No weather alerts right now.")

    # --- five big cards
    cols = st.columns(5)
    if temp is not None:
        t = float(temp.max())
        sub = f"Humidity up to {float(hum.max()):.0f}%" if hum is not None else "Highest in the next 24h"
        card(cols[0], "🌡️", "Heat", f"{t:.0f}°C", lvl_temp(t), sub)
    if aqi is not None:
        a = float(aqi.max())
        card(cols[1], "😷", "Air quality", f"{a:.0f}", lvl_aqi(a), aqi_category(a) + " (AQI, peak)")
    if rain is not None:
        p = float(rain.max()) * 100
        mm = f"Up to {float(precip.max()):.1f} mm/h" if precip is not None else "Chance of rain"
        card(cols[2], "🌧️", "Rain", f"{p:.0f}%", lvl_rain(p), mm)
    if uv is not None:
        u = float(uv.max())
        card(cols[3], "☀️", "Sun (UV)", f"{u:.0f}", lvl_uv(u), "Wear sunscreen at 3 or more" if u >= 3 else "Safe for most people")
    if wind is not None:
        w = float(wind.max())
        d = ""
        wd = series(curve, "wind_deg")
        if wd is not None:
            ang = np.rad2deg(np.arctan2(np.sin(np.deg2rad(wd)).mean(), np.cos(np.deg2rad(wd)).mean()))
            d = f"From the {compass(ang)}"
        card(cols[4], "💨", "Wind", f"{w:.0f} km/h", lvl_wind(w), d or "Peak speed")
    st.markdown('<div class="aw-legend">🟢 fine &nbsp; 🟡 be careful &nbsp; 🔴 take care. '
                'Numbers show the highest value expected in the next 24 hours.</div>', unsafe_allow_html=True)

    # --- report (short, hidden by default)
    if has(reports, "time", "headline", "report"):
        r = reports.sort_values("time").iloc[-1]
        st.markdown(f"#### 📰 {r['headline']}")
        with st.expander("Read the full weather report"):
            st.write(r["report"])
            how = "an AI (LLM)" if r.get("source") == "llm" else "a standard template (AI was unavailable)"
            st.caption(f"Written by {how} • {lt(r['time'])} PKT")

    st.caption("Want to see how the forecast changes through the day? Open the **Charts** tab.")


with tab_today:
    page_today()


# ================================================================== CHARTS
@safe
def page_charts():
    if curve is None:
        st.info("The forecast is not ready yet. Please check back in a little while.")
        return
    st.caption("Grey line = what really happened. Coloured dashed line = what we expect in the next 24 hours.")
    c1, c2 = st.columns(2)
    with c1:
        chart("Temperature (°C)", ob("temp_c"), series(curve, "temp"), "°C", "#f97316")
        chart("Chance of rain (%)", None, None if series(curve, "rain") is None else series(curve, "rain") * 100,
              "%", "#2563eb", ydomain=[0, 100])
        chart("Sun strength (UV index)", ob("uv_index"), series(curve, "uv"), "UV", "#9333ea")
    with c2:
        chart("Air quality (AQI, lower is better)", ob("aqi"), series(curve, "aqi"), "US AQI", "#dc2626")
        chart("Wind speed (km/h)", ob("wind_speed", 3.6), series(curve, "wind_speed", 3.6), "km/h", "#16a34a")
        chart("Humidity (%)", ob("humidity"), series(curve, "humidity"), "%", "#0891b2")
    with st.expander("More details (rain amount, wind direction, models used)"):
        m1, m2 = st.columns(2)
        with m1:
            chart("Rain amount (mm per hour)", ob("rain_mm_1h"), series(curve, "precip"), "mm/h", "#1d4ed8", height=230)
        with m2:
            chart("Wind direction (0=N, 90=E, 180=S)", ob("wind_deg"), series(curve, "wind_deg"), "degrees", "#6b7280",
                  points=True, height=230)
        if has(ledger, "metric", "model_family", "model_version", "model_skill", "run_time"):
            fam = ledger.sort_values("run_time").drop_duplicates("metric", keep="last")[
                ["metric", "model_family", "model_version", "model_skill"]]
            st.markdown("**Which model made each forecast?**")
            st.dataframe(fam.rename(columns={"model_skill": "skill vs naive (lower = better)"}),
                         hide_index=True, width="stretch")


with tab_charts:
    page_charts()


# ================================================================== REVIEWERS
with tab_rev:
    st.caption("Technical details for project reviewers: agents, logs, EDA, models, SHAP and drift.")
    t_ag, t_eda, t_mod, t_dr = st.tabs(["🤖 Agent activity", "🔎 EDA", "🧠 Models & SHAP", "🚨 Drift & monitoring"])

    # ---------------------------------------------------------- agent activity
    @safe
    def sec_agents():
        st.subheader("Alert Agent")
        if not has(alerts, "time", "severity", "rule"):
            st.info("No alerts have been sent yet.")
        else:
            a = alerts.sort_values("time", ascending=False).head(50).copy()
            a["time"] = pkt(a["time"])
            if "peak_time" in a.columns:
                a["peak_time"] = pkt(a["peak_time"])
            show = [c for c in ["time", "severity", "metric", "rule", "value", "peak_time", "source"] if c in a.columns]
            st.dataframe(a[show], hide_index=True, width="stretch")
            for r in a.head(5).itertuples():
                with st.expander(f"{SEV_ICON.get(r.severity, '🟡')} {r.rule} ({r.time:%d %b %H:%M})"):
                    st.markdown(f"**Public:** {getattr(r, 'public', '')}\n\n**Sensitive groups:** {getattr(r, 'sensitive', '')}\n\n"
                                f"**Outdoor workers:** {getattr(r, 'workers', '')}")
        st.subheader("LLM calls")
        if not has(calls, "status"):
            st.info("No LLM calls have been logged yet.")
        else:
            okm = calls["status"] == "success"
            m = st.columns(4)
            m[0].metric("Total calls", len(calls))
            m[1].metric("Success rate", f"{okm.mean() * 100:.0f}%")
            m[2].metric("Failed / invalid / skipped", int((~okm).sum()))
            lat = calls.loc[okm, "latency_s"].mean() if okm.any() and "latency_s" in calls.columns else None
            m[3].metric("Avg latency (successful)", f"{lat:.2f}s" if lat is not None and pd.notna(lat) else "-")
            cc = calls.sort_values("time", ascending=False).head(100).copy()
            cc["time"] = pkt(cc["time"])
            show = [c for c in ["time", "agent", "model", "status", "latency_s", "fallback_used", "error"] if c in cc.columns]
            st.dataframe(cc[show], hide_index=True, width="stretch")
            if {"prompt", "response", "agent"}.issubset(calls.columns):
                with st.expander("Latest prompt / response"):
                    last = calls.sort_values("time").iloc[-1]
                    st.caption(f"{last['agent']} • {last['status']}")
                    st.code(str(last["prompt"])[:3000])
                    st.code(str(last["response"])[:3000] or "(no response)")
        st.subheader("❌ Failed agent calls (failure log)")
        if not has(fails, "time"):
            st.success("No failed LLM calls.")
        else:
            f = fails.sort_values("time", ascending=False).copy()
            f["time"] = pkt(f["time"])
            show = [c for c in ["time", "agent", "model", "status", "error", "latency_s"] if c in f.columns]
            st.dataframe(f[show], hide_index=True, width="stretch")
        st.subheader("Weather reports")
        if has(reports, "time", "headline", "report"):
            for r in reports.sort_values("time", ascending=False).head(5).itertuples():
                with st.expander(f"{r.headline} — {lt(r.time)} PKT ({getattr(r, 'source', '')})"):
                    st.write(r.report)
        else:
            st.info("No reports yet.")

    with t_ag:
        sec_agents()

    # ---------------------------------------------------------- EDA
    @safe
    def sec_eda():
        eda = ROOT / "eda_output"
        st.subheader("Exploratory data analysis")
        if (eda / "summary.csv").exists():
            st.dataframe(pd.read_csv(eda / "summary.csv"), hide_index=True, width="stretch")
        pngs = sorted(eda.glob("*.png")) if eda.exists() else []
        if not pngs:
            st.info("No EDA plots found. Run `python src/eda.py` and push the eda_output/ folder to GitHub.")
        for p in pngs:
            st.image(str(p), caption=p.stem.replace("_", " ").title(), width="stretch")

    with t_eda:
        sec_eda()

    # ---------------------------------------------------------- models + SHAP
    @safe
    def sec_models():
        out = ROOT / "training_output"
        st.subheader("Model comparison (validation: last 14 days)")
        if (out / "results.csv").exists():
            res = pd.read_csv(out / "results.csv")
            st.caption("RMSE (lower = better). `skill` = RMSE / naive RMSE; below 1 means better than the naive baseline "
                       "(value from 24 hours ago).")
            st.dataframe(res.pivot(index="target", columns="family", values="rmse").round(3), width="stretch")
            if (out / "best_models.csv").exists():
                st.markdown("**Best model per target**")
                st.dataframe(pd.read_csv(out / "best_models.csv").round(3), hide_index=True, width="stretch")
            st.markdown("**All metrics (RMSE, MAE, R²)**")
            st.dataframe(res.round(3), hide_index=True, width="stretch")
        else:
            st.info("Training has not run yet: `python src/training.py`")
        if (out / "val_predictions.csv").exists():
            vp = pd.read_csv(out / "val_predictions.csv", parse_dates=["target_time"])
            metric = st.selectbox("Validation: actual vs predicted", sorted(vp["target"].unique()))
            v = vp[vp["target"] == metric]
            long = v.melt(id_vars="target_time", value_vars=["actual", "predicted", "naive"], var_name="series")
            st.altair_chart(alt.Chart(long).mark_line().encode(x="target_time:T", y="value:Q", color="series:N")
                            .properties(height=260), width="stretch")
        st.subheader("SHAP explanations (Random Forest)")
        shaps = sorted(out.glob("shap_*.png")) if out.exists() else []
        if shaps:
            cols = st.columns(2)
            for i, p in enumerate(shaps):
                cols[i % 2].image(str(p), caption=p.stem.replace("shap_", ""), width="stretch")
        else:
            st.info("SHAP plots appear in `training_output/` after training.")
        if (out / "registry_log.csv").exists():
            st.subheader("Model Registry decisions")
            st.dataframe(pd.read_csv(out / "registry_log.csv"), hide_index=True, width="stretch")

    with t_mod:
        sec_models()

    # ---------------------------------------------------------- drift
    @safe
    def sec_drift():
        st.subheader("Drift Agent")
        if not has(drift, "time", "metric", "drift_type", "drifted"):
            st.info("No drift check has run yet.")
            return
        d = drift.copy()
        latest = d[d["time"] == d["time"].max()].copy()
        latest["status"] = np.where(latest["drifted"].astype(bool), "🔴 DRIFT", "🟢 ok")
        st.caption(f"Latest check: {lt(d['time'].max())} PKT")
        show = [c for c in ["metric", "drift_type", "score", "threshold", "status", "action_taken", "detail"] if c in latest.columns]
        st.dataframe(latest[show], hide_index=True, width="stretch")
        events = d[d["drifted"].astype(bool)].sort_values("time", ascending=False).copy()
        st.markdown("**Drift events**")
        if events.empty:
            st.success("No drift events so far.")
        else:
            events["time"] = pkt(events["time"])
            show = [c for c in ["time", "metric", "drift_type", "score", "threshold", "action_taken"] if c in events.columns]
            st.dataframe(events[show], hide_index=True, width="stretch")
        if "score" not in d.columns:
            return
        dd = d.dropna(subset=["score"]).copy()
        dd["time"] = pkt(dd["time"])
        for typ, title in (("data", "Data drift: KS score (live vs training features)"),
                           ("model", "Model drift: recent RMSE / validation RMSE")):
            x = dd[dd["drift_type"] == typ]
            if len(x):
                line = alt.Chart(x).mark_line(point=True).encode(
                    x=alt.X("time:T", title="Karachi time"), y=alt.Y("score:Q", title="score"), color="metric:N",
                    tooltip=["time:T", "metric:N", "score:Q", "threshold:Q"])
                layers = [line]
                if "threshold" in x.columns and x["threshold"].notna().any():   # red dashed line = drift threshold
                    thr = float(x["threshold"].dropna().iloc[-1])
                    layers.append(alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color="red", strokeDash=[5, 4]).encode(y="y:Q"))
                st.altair_chart(alt.layer(*layers).properties(title=title, height=260), width="stretch")

    with t_dr:
        sec_drift()
