"""AgentWeather dashboard (Streamlit).

Chalane ka tareeqa (laptop par):   streamlit run dashboard/app.py
Deploy: Streamlit Community Cloud -> main file `dashboard/app.py`, Secrets mein HOPSWORKS_API_KEY daalo.

Data kahan se: Hopsworks Feature Store (forecast ledger, alerts, reports, agent logs, drift log, features).
Agar HOPSWORKS_API_KEY nahi hai to local demo data (local_store/) dikhata hai.
"""
import os
import sys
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

from alert_rules import PKT, compass, evaluate_rules, local_time  # noqa: E402
from store import get_store  # noqa: E402

SEV_ICON = {"severe": "🔴", "warning": "🟠", "advisory": "🟡"}
RAIN_THR = 0.1


@st.cache_resource(show_spinner="Hopsworks se connect ho raha hoon ...")
def store():
    return get_store()


@st.cache_data(ttl=300, show_spinner=False)
def log(name: str) -> pd.DataFrame:
    return store().read_log(name)


@st.cache_data(ttl=300, show_spinner=False)
def features(since):
    return store().features(since=since)


def pkt(ts):
    return pd.to_datetime(ts, utc=True).dt.tz_convert(PKT).dt.tz_localize(None)


def aqi_category(v):
    return ("Good" if v <= 50 else "Moderate" if v <= 100 else "Unhealthy (sensitive)" if v <= 150
            else "Unhealthy" if v <= 200 else "Very unhealthy" if v <= 300 else "Hazardous")


def build_curve(ledger):
    """Agle 24 ghante ki forecast: newest 24 origin rows (jin ka target abhi nahi), har origin ka latest model."""
    if ledger.empty:
        return None
    l = ledger.sort_values("run_time").drop_duplicates(["origin_time", "metric"], keep="last")
    cur = l[l["origin_time"] > l["origin_time"].max() - pd.Timedelta(hours=24)]
    return cur.pivot(index="target_time", columns="metric", values="forecast").sort_index()


def chart(title, obs, fc, unit, color="#1f77b4", points=False):
    parts = []
    if obs is not None and len(obs):
        parts.append(pd.DataFrame({"time": obs.index, "value": obs.values, "series": "Observed"}))
    parts.append(pd.DataFrame({"time": fc.index, "value": fc.values, "series": "Forecast (next 24h)"}))
    d = pd.concat(parts)
    d["time"] = pkt(d["time"])
    mark = alt.Chart(d).mark_point(size=28, filled=True) if points else alt.Chart(d).mark_line(strokeWidth=2.2)
    base = mark.encode(
        x=alt.X("time:T", title=None, axis=alt.Axis(format="%a %H:%M", labelOverlap=True)),
        y=alt.Y("value:Q", title=unit, scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", scale=alt.Scale(domain=["Observed", "Forecast (next 24h)"],
                                                     range=["#8a8a8a", color]),
                        legend=alt.Legend(orient="top", title=None, symbolType="stroke")),
        strokeDash=alt.condition(alt.datum.series == "Observed", alt.value([1, 0]), alt.value([5, 3])),
        tooltip=["time:T", "series:N", alt.Tooltip("value:Q", format=".2f")])
    st.altair_chart(base.properties(title=title, height=320), width="stretch")


# ------------------------------------------------------------------ data
st.title("🌤️ AgentWeather: Karachi 24-hour forecast")
ledger, alerts, reports = log("forecast_ledger"), log("alerts"), log("weather_reports")
calls, fails, drift = log("agent_call_log"), log("failure_log"), log("drift_log")
curve = build_curve(ledger)

with st.sidebar:
    st.markdown("### Data source")
    st.write("🟢 Hopsworks Feature Store" if store().kind == "hopsworks" else "🟡 Local demo data (no Hopsworks key)")
    if st.button("🔄 Refresh now"):
        st.cache_data.clear()
        st.rerun()
    if not ledger.empty:
        st.caption(f"Last agent run: {local_time(ledger['run_time'].max())} PKT")
    st.caption("Pipeline: GitHub Actions (hourly) → Hopsworks → LangGraph agents → this dashboard.")

obs = None
if curve is not None:
    try:
        obs = features((curve.index.min() - pd.Timedelta(hours=72)).to_pydatetime()).set_index("timestamp")
        obs = obs[obs.index <= curve.index.min()]
    except Exception as e:
        st.warning(f"Observed data load nahi hua: {e}")

tab_fc, tab_agents, tab_eda, tab_models, tab_drift = st.tabs(
    ["📈 Forecast", "🤖 Agent activity", "🔎 EDA", "🧠 Models & SHAP", "🚨 Drift & monitoring"])

# ================================================================== forecast tab
with tab_fc:
    if curve is None:
        st.info("Abhi forecast nahi hai. Pehle hourly pipeline / `python src/run_agents.py` chalao.")
    else:
        ref_now = ledger["origin_time"].max()
        # --- active alerts
        act = alerts[alerts["time"] >= alerts["time"].max() - pd.Timedelta(hours=24)] if len(alerts) else alerts
        if len(act):
            st.subheader("Active alerts")
            for a in act.sort_values("time", ascending=False).drop_duplicates("signature").itertuples():
                box = {"severe": st.error, "warning": st.warning}.get(a.severity, st.info)
                box(f"{SEV_ICON[a.severity]} **{a.severity.upper()}** — {a.rule}. Peak around {local_time(a.peak_time)} PKT.")
                with st.expander("Messages by audience"):
                    st.markdown(f"**General public:** {a.public}\n\n**Sensitive groups:** {a.sensitive}\n\n"
                                f"**Outdoor workers:** {a.workers}\n\n_source: {a.source}_")
        else:
            st.success("No active weather alerts.")

        # --- news report
        if len(reports):
            r = reports.sort_values("time").iloc[-1]
            st.subheader(r["headline"])
            st.write(r["report"])
            st.caption(f"Weather Report Agent • {local_time(r['time'])} PKT • written by "
                       f"{'LLM (Groq)' if r['source'] == 'llm' else 'template fallback'}")

        # --- six metric cards
        cur = obs.iloc[-1] if obs is not None and len(obs) else None
        st.subheader("Next 24 hours")
        c = st.columns(6)
        def card(col, label, now_v, peak_v, fmt, extra=""):
            col.metric(label, fmt(now_v) if now_v is not None else "-", f"peak {fmt(peak_v)} {extra}", delta_color="off")
        card(c[0], "AQI (now)", cur["aqi"] if cur is not None else None, curve["aqi"].max(), lambda v: f"{v:.0f}",
             f"· {aqi_category(curve['aqi'].max())}")
        card(c[1], "Temperature °C", cur["temp_c"] if cur is not None else None, curve["temp"].max(), lambda v: f"{v:.1f}")
        c[2].metric("Rain chance (peak)", f"{curve['rain'].max() * 100:.0f}%", f"max {curve['precip'].max():.1f} mm/h", delta_color="off")
        card(c[3], "Humidity %", cur["humidity"] if cur is not None else None, curve["humidity"].max(), lambda v: f"{v:.0f}")
        card(c[4], "UV index", cur["uv_index"] if cur is not None else None, curve["uv"].max(), lambda v: f"{v:.1f}")
        wd = np.rad2deg(np.arctan2(np.sin(np.deg2rad(curve["wind_deg"])).mean(), np.cos(np.deg2rad(curve["wind_deg"])).mean()))
        c[5].metric("Wind (km/h)", f"{(cur['wind_speed'] * 3.6 if cur is not None else curve['wind_speed'].iloc[0] * 3.6):.0f}",
                    f"from {compass(wd)} · peak {curve['wind_speed'].max() * 3.6:.0f}", delta_color="off")

        # --- charts
        def ob(col):
            return obs[col] if obs is not None and col in obs else None
        g1, g2, g3 = st.columns(3)
        with g1:
            chart("AQI", ob("aqi"), curve["aqi"], "US AQI", "#d62728")
            chart("UV index", ob("uv_index"), curve["uv"], "UV", "#9467bd")
        with g2:
            chart("Temperature", ob("temp_c"), curve["temp"], "°C", "#ff7f0e")
            chart("Wind speed", ob("wind_speed"), curve["wind_speed"], "m/s", "#2ca02c")
        with g3:
            chart("Humidity", ob("humidity"), curve["humidity"], "%", "#17becf")
            chart("Precipitation", ob("rain_mm_1h"), curve["precip"], "mm/h", "#1f77b4")
        g4, g5 = st.columns(2)
        with g4:
            chart("Rain probability (model)", None, curve["rain"] * 100, "%", "#1f77b4")
        with g5:
            chart("Wind direction", ob("wind_deg"), curve["wind_deg"], "degrees (0=N, 90=E)", "#7f7f7f", points=True)
        fam = ledger.sort_values("run_time").drop_duplicates("metric", keep="last")[["metric", "model_family", "model_version", "model_skill"]]
        with st.expander("Which model produced each forecast?"):
            st.dataframe(fam.rename(columns={"model_skill": "skill vs naive (lower=better)"}), hide_index=True)

# ================================================================== agent activity
with tab_agents:
    st.subheader("Alert Agent")
    if alerts.empty:
        st.info("Abhi tak koi alert nahi bheja gaya.")
    else:
        a = alerts.sort_values("time", ascending=False).head(50).copy()
        a["time"], a["peak_time"] = pkt(a["time"]), pkt(a["peak_time"])
        st.dataframe(a[["time", "severity", "metric", "rule", "value", "peak_time", "source"]], hide_index=True, width="stretch")
        for r in a.head(5).itertuples():
            with st.expander(f"{SEV_ICON[r.severity]} {r.rule} ({r.time:%d %b %H:%M})"):
                st.markdown(f"**Public:** {r.public}\n\n**Sensitive groups:** {r.sensitive}\n\n**Outdoor workers:** {r.workers}")
    st.subheader("LLM calls")
    if calls.empty:
        st.info("Abhi tak koi LLM call log nahi hui.")
    else:
        ok = (calls["status"] == "success").mean()
        m = st.columns(4)
        m[0].metric("Total calls", len(calls)); m[1].metric("Success rate", f"{ok * 100:.0f}%")
        m[2].metric("Failed / invalid / skipped", int((calls["status"] != "success").sum()))
        m[3].metric("Avg latency (successful)", f"{calls.loc[calls['status'] == 'success', 'latency_s'].mean():.2f}s"
                    if (calls["status"] == "success").any() else "-")
        cc = calls.sort_values("time", ascending=False).head(100).copy()
        cc["time"] = pkt(cc["time"])
        st.dataframe(cc[["time", "agent", "model", "status", "latency_s", "fallback_used", "error"]], hide_index=True, width="stretch")
        with st.expander("Latest prompt / response"):
            last = calls.sort_values("time").iloc[-1]
            st.caption(f"{last['agent']} • {last['status']}")
            st.code(last["prompt"][:3000]); st.code(last["response"][:3000] or "(no response)")
    st.subheader("❌ Failed agent calls (failure log)")
    if fails.empty:
        st.success("Koi failed LLM call nahi.")
    else:
        f = fails.sort_values("time", ascending=False).copy(); f["time"] = pkt(f["time"])
        st.dataframe(f[["time", "agent", "model", "status", "error", "latency_s"]], hide_index=True, width="stretch")
    st.subheader("Weather reports")
    if len(reports):
        for r in reports.sort_values("time", ascending=False).head(5).itertuples():
            with st.expander(f"{r.headline} — {local_time(r.time)} PKT ({r.source})"):
                st.write(r.report)

# ================================================================== EDA
with tab_eda:
    eda = ROOT / "eda_output"
    st.subheader("Exploratory data analysis")
    if (eda / "summary.csv").exists():
        st.dataframe(pd.read_csv(eda / "summary.csv"), hide_index=True, width="stretch")
    pngs = sorted(eda.glob("*.png")) if eda.exists() else []
    if not pngs:
        st.info("EDA plots nahi mile. `python src/eda.py` chalao aur eda_output/ ko git mein push karo.")
    for p in pngs:
        st.image(str(p), caption=p.stem.replace("_", " ").title(), width="stretch")

# ================================================================== models + SHAP
with tab_models:
    out = ROOT / "training_output"
    st.subheader("Model comparison (validation: last 14 days)")
    if (out / "results.csv").exists():
        res = pd.read_csv(out / "results.csv")
        st.caption("RMSE (kam = behtar). `skill` = RMSE / naive RMSE; 1 se kam matlab naive baseline (24 ghante pehle wali value) se behtar.")
        st.dataframe(res.pivot(index="target", columns="family", values="rmse").round(3), width="stretch")
        if (out / "best_models.csv").exists():
            st.markdown("**Best model per target**")
            st.dataframe(pd.read_csv(out / "best_models.csv").round(3), hide_index=True, width="stretch")
        st.markdown("**All metrics (RMSE, MAE, R²)**")
        st.dataframe(res.round(3), hide_index=True, width="stretch")
    else:
        st.info("Training abhi nahi chali: `python src/training.py`")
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
        st.info("SHAP plots training ke baad `training_output/` mein aate hain.")
    if (out / "registry_log.csv").exists():
        st.subheader("Model Registry decisions")
        st.dataframe(pd.read_csv(out / "registry_log.csv"), hide_index=True, width="stretch")

# ================================================================== drift
with tab_drift:
    st.subheader("Drift Agent")
    if drift.empty:
        st.info("Abhi tak drift check nahi hua.")
    else:
        d = drift.copy()
        latest = d[d["time"] == d["time"].max()].copy()
        latest["status"] = np.where(latest["drifted"], "🔴 DRIFT", "🟢 ok")
        st.caption(f"Latest check: {local_time(d['time'].max())} PKT")
        st.dataframe(latest[["metric", "drift_type", "score", "threshold", "status", "action_taken", "detail"]],
                     hide_index=True, width="stretch")
        events = d[d["drifted"]].sort_values("time", ascending=False).copy()
        st.markdown("**Drift events**")
        if events.empty:
            st.success("Abhi tak koi drift event nahi.")
        else:
            events["time"] = pkt(events["time"])
            st.dataframe(events[["time", "metric", "drift_type", "score", "threshold", "action_taken"]],
                         hide_index=True, width="stretch")
        dd = d.dropna(subset=["score"]).copy(); dd["time"] = pkt(dd["time"])
        for typ, title in (("data", "Data drift: KS score (live vs training features)"),
                           ("model", "Model drift: recent RMSE / validation RMSE")):
            x = dd[dd["drift_type"] == typ]
            if len(x):
                line = alt.Chart(x).mark_line(point=True).encode(
                    x=alt.X("time:T", title="Karachi time"), y=alt.Y("score:Q", title="score"), color="metric:N",
                    tooltip=["time:T", "metric:N", "score:Q", "threshold:Q"])
                layers = [line]
                if x["threshold"].notna().any():   # red dashed line = drift threshold
                    thr = float(x["threshold"].dropna().iloc[-1])
                    layers.append(alt.Chart(pd.DataFrame({"y": [thr]})).mark_rule(color="red", strokeDash=[5, 4]).encode(y="y:Q"))
                st.altair_chart(alt.layer(*layers).properties(title=title, height=260), width="stretch")
