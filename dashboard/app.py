"""Streamlit control room for the freight delay simulator."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
import streamlit as st
import joblib
from config import DATA_DIR, ARTIFACTS_DIR
from models.predict import predict
from data.live import build_live_shipments, get_api_key
from data.corridors import build_corridor_baselines
from data.generate_trips import VEHICLE_SPEED_FACTOR
from optimization.monte_carlo import optimize, backtest, N_MONTE_CARLO

st.set_page_config(page_title="Freight Delay Simulator", layout="wide")
st.title("Multi-Source Supply Chain & Freight Delay Simulator")
st.caption("Corridor synthesis -> signals -> probabilistic delay -> Monte Carlo dispatch optimization")

def ensure_built():
    """First run on a fresh deploy: build the training data and models."""
    if not (DATA_DIR/"trips_features.parquet").exists():
        with st.spinner("Building training data (first run only)..."):
            from scripts.build_data import main as build
            build()
    if not (ARTIFACTS_DIR/"features.joblib").exists():
        with st.spinner("Training models (first run only)..."):
            from scripts.train_models import main as fit
            fit()

def tomtom_key():
    key = get_api_key()
    if key:
        return key
    try:
        return st.secrets.get("TOMTOM_API_KEY", "")
    except Exception:  # no secrets file
        return ""

@st.cache_data(ttl=900, show_spinner="Fetching live signals...")
def load_live(_key, has_key, vehicle, queue, toll):
    base = build_corridor_baselines()
    return build_live_shipments(base, _key, vehicle, queue, toll)

def live_view():
    st.sidebar.header("Live controls")
    vehicle = st.sidebar.selectbox("Vehicle", list(VEHICLE_SPEED_FACTOR))
    queue = st.sidebar.slider("Expected loading queue (hr)", 0.0, 6.0, 0.8, 0.1)
    toll = st.sidebar.slider("Expected toll delay (hr)", 0.0, 3.0, 0.25, 0.05)
    if st.sidebar.button("Refresh now"):
        load_live.clear()
    key = tomtom_key()
    if not key:
        st.info("TOMTOM_API_KEY is not set: weather is live, traffic is held neutral.")
    live, warnings = load_live(key, bool(key), vehicle, queue, toll)
    for w in warnings:
        st.warning(w)
    if live.empty:
        st.error("No live data available. Check the connection and try Refresh.")
        return
    out = optimize(predict(live))
    st.caption(f"Dispatch time {out['dispatch_time'].iloc[0]:%d %b %Y %H:%M} IST. "
               "Signals are live; the delay model is trained on synthetic shipment history.")
    st.dataframe(out[["corridor","precip_6h","wind_6h","vis_6h","traffic_delay_hr","traffic_source",
                      "sla_hours","q50","q90","breach_prob","recommended_policy","expected_cost"]],
                 hide_index=True)
    st.bar_chart(out.set_index("corridor")["breach_prob"])

@st.cache_data
def load_data():
    df = pd.read_parquet(DATA_DIR/"trips_features.parquet")
    return df

@st.cache_resource
def load_models():
    from models.predict import load_models as lm
    return lm()

ensure_built()

if st.sidebar.radio("Mode", ["Live", "Simulation"]) == "Live":
    live_view()
    st.stop()

df = load_data()

st.sidebar.header("Scenario controls")
weather_sev = st.sidebar.slider("Weather severity multiplier", 0.5, 2.0, 1.0, 0.1)
hub_cong = st.sidebar.slider("Hub congestion level", 0.0, 1.0, 0.5, 0.05)
sla_penalty = st.sidebar.slider("SLA penalty (INR/hr)", 50.0, 500.0, 120.0, 10.0)
risk_tol = st.sidebar.slider("SLA risk tolerance (breach prob)", 0.1, 0.8, 0.35, 0.05)
sample_n = st.sidebar.slider("Shipments to simulate", 200, 2000, 500, 100)

# prepare sample
work = df.sample(n=sample_n, random_state=42).copy()
# apply scenario adjustments
work["precip_6h"] = work["precip_6h"] * weather_sev
work["wind_6h"] = work["wind_6h"] * weather_sev
work["hub_congestion"] = np.clip(work["hub_congestion"]*0 + hub_cong, 0, 1)
work["hub_cong_12h"] = work["hub_congestion"]

# predict
work = predict(work)

# optimize
opt = optimize(work, sla_penalty=sla_penalty, risk_tol=risk_tol, n=300)
res = backtest(opt)

col1, col2, col3 = st.columns(3)
col1.metric("Simulator expected cost", f"{res['cost_simulator']:,.0f}")
col2.metric("Always cheapest cost", f"{res['cost_always_cheapest']:,.0f}")
col3.metric("Always fastest cost", f"{res['cost_always_fastest']:,.0f}")

col4, col5, col6 = st.columns(3)
col4.metric("On-time: simulator", f"{res['ontime_simulator']*100:.1f}%")
col5.metric("On-time: cheapest", f"{res['ontime_always_cheapest']*100:.1f}%")
col6.metric("On-time: fastest", f"{res['ontime_always_fastest']*100:.1f}%")

st.subheader("Savings")
st.write(f"Savings vs always-cheapest: {res['savings_vs_cheapest']:,.0f} INR")
st.write(f"Savings vs always-fastest: {res['savings_vs_fastest']:,.0f} INR")

st.subheader("Recommended policy mix")
st.bar_chart(opt["recommended_policy"].value_counts())

st.subheader("Sample shipments")
st.dataframe(opt[["shipment_id","corridor","sla_hours","q50","q90","breach_prob","recommended_policy","expected_cost"]].head(20))

st.subheader("Cost distribution by policy")
import matplotlib.pyplot as plt
fig, ax = plt.subplots()
for p in ["cost_standard","cost_expedite","cost_split"]:
    ax.hist(opt[p], bins=30, alpha=0.5, label=p)
ax.legend(); ax.set_xlabel("Expected cost (INR)"); ax.set_ylabel("Count")
st.pyplot(fig)
