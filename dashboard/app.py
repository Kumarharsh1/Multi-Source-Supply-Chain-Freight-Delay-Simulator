"""Streamlit control room for the freight delay simulator."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import math
import numpy as np
import pandas as pd
import streamlit as st
from config import DATA_DIR, ARTIFACTS_DIR
from models.predict import predict
from data.live import apply_promise, best_routes, build_live_shipments, get_api_key
from config import COORDS
import pydeck as pdk
from dashboard.scene import scene_html
from data.corridors import build_corridor_baselines
from data.generate_trips import VEHICLE_SPEED_FACTOR
from optimization.monte_carlo import optimize, backtest

st.set_page_config(page_title="Freight Delay Simulator", page_icon="🚚", layout="wide")

st.markdown("""<style>
.hero{background:linear-gradient(120deg,#0f2a4a,#1d5fa8);color:#fff;padding:26px 30px;border-radius:18px;margin-bottom:18px}
.hero h1{color:#fff;margin:0;font-size:1.9rem;padding:0}
.hero p{margin:6px 0 0;opacity:.9}
.card{background:#fff;color:#1a2433;border:1px solid #e3e8ef;border-left:7px solid var(--c);border-radius:14px;
      padding:16px 18px;margin-bottom:14px;box-shadow:0 2px 8px rgba(16,42,74,.07)}
.card h4{margin:0;padding:0;color:#1a2433;font-size:1.05rem}
.badge{display:inline-block;background:var(--c);color:#fff;border-radius:20px;padding:2px 11px;font-size:.78rem;font-weight:600;margin:8px 0}
.big{font-size:2rem;font-weight:700;line-height:1.1}
.muted{color:#5b6778;font-size:.85rem}
.bar{background:#edf0f5;border-radius:6px;height:8px;margin:8px 0 10px}
.bar div{background:var(--c);height:8px;border-radius:6px}
.act{background:#f3f6fa;border-radius:8px;padding:7px 10px;font-size:.88rem;margin-top:8px}
</style>
<div class="hero"><h1>🚚 Freight Delay Simulator</h1>
<p>If a truck leaves right now, will it reach on time? Live weather and traffic on 8 Indian freight routes.</p></div>
""", unsafe_allow_html=True)

ACTIONS = {
    "standard": "✅ Send as normal",
    "expedite": "⚡ Send express (costs more, arrives sooner)",
    "split_inventory": "📦 Keep backup stock near the destination",
}

def risk_level(p):
    if p < 0.35:
        return "Low risk", "#15803d"
    if p < 0.65:
        return "Watch", "#b45309"
    return "High risk", "#b91c1c"

def hours(h):
    m = int(round(h * 60))
    return f"{m // 60}h {m % 60:02d}m"

def route_card(r, options):
    level, color = risk_level(r.breach_prob)
    traffic = "traffic not available" if pd.isna(r.traffic_delay_hr) else f"traffic +{hours(r.traffic_delay_hr)}"
    weather = ("weather unavailable" if r.weather_source == "unavailable" else
               f"🌧 {r.rain_now:.1f} mm/h · 💨 {r.wind_6h:.0f} km/h · 👁 {r.vis_6h:.1f} km")
    via = f"Fastest now: Route {r.route}" + (f" via {r.roads}" if r.roads else "")
    drive = "" if pd.isna(r.live_travel_hr) else f" · {r.route_km:,.0f} km · {hours(r.live_travel_hr)} drive"
    return f"""<div class="card" style="--c:{color}">
<h4>{r.corridor.replace("-", " → ")}</h4><span class="badge">{level}</span>
<div class="muted">{via}{drive} · {options} road option(s)</div>
<div class="big">{r.breach_prob:.0%} <span class="muted">chance of being late</span></div>
<div class="bar"><div style="width:{r.breach_prob:.0%}"></div></div>
<div class="muted">Expected <b>{hours(r.q50)}</b> · promised <b>{hours(r.sla_hours)}</b></div>
<div class="muted">{weather} · 🚦 {traffic}</div>
<div class="act">{ACTIONS[r.recommended_policy]}</div></div>"""

def option_table(rows):
    return pd.DataFrame([{
        "Route": r.route, "Roads": r.roads or "not available",
        "Distance (km)": None if pd.isna(r.route_km) else round(r.route_km),
        "Drive now": "not available" if pd.isna(r.live_travel_hr) else hours(r.live_travel_hr),
        "Traffic delay": "not available" if pd.isna(r.traffic_delay_hr) else hours(r.traffic_delay_hr),
        "Rain now (mm/h)": round(r.rain_now, 1), "Wind (km/h)": round(r.wind_6h),
        "Visibility (km)": round(r.vis_6h, 1), "Chance late": f"{r.breach_prob:.0%}", "Weather from": r.weather_source,
    } for r in rows.sort_values("route").itertuples()])

def route_map(out):
    corridor = st.selectbox("Choose a corridor", sorted(out["corridor"].unique()),
                            format_func=lambda c: c.replace("-", " → "))
    rows = out[out["corridor"] == corridor]
    st.dataframe(option_table(rows), hide_index=True)
    palette = {"A": [29, 95, 168], "B": [217, 119, 6], "C": [124, 58, 237]}
    lines = [{"name": f"Route {r.route} {r.roads}", "color": palette[r.route],
              "path": [[lon, lat] for lat, lon in r.path]} for r in rows.sort_values("route").itertuples()]
    origin, dest = (COORDS[c] for c in corridor.split("-"))
    ends = [{"position": [p[1], p[0]]} for p in (origin, dest)]
    span = max(abs(origin[0] - dest[0]), abs(origin[1] - dest[1]), 1)
    layers = [
        pdk.Layer("PathLayer", lines[::-1], get_path="path", get_color="color",
                  width_min_pixels=4, pickable=True),
        pdk.Layer("ScatterplotLayer", ends, get_position="position", get_fill_color=[185, 28, 28],
                  radius_min_pixels=7),
    ]
    view = pdk.ViewState(latitude=(origin[0] + dest[0]) / 2, longitude=(origin[1] + dest[1]) / 2,
                         zoom=max(4, 8 - math.log2(span)))
    st.pydeck_chart(pdk.Deck(layers=layers, map_style=None, initial_view_state=view, tooltip={"text": "{name}"}))
    st.caption("Blue: Route A. Orange: Route B. Purple: Route C. Without traffic data the line is only approximate.")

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

def api_key(name):
    key = get_api_key(name)
    if key:
        return key
    try:
        return st.secrets.get(name, "")
    except Exception:  # no secrets file
        return ""

@st.cache_data(ttl=900, show_spinner="Fetching live signals...")
def load_live(_key, has_key, _weather_key, has_weather_key, vehicle, queue, toll):
    base = build_corridor_baselines()
    return build_live_shipments(base, _key, vehicle, queue, toll, weather_key=_weather_key)

def live_view():
    st.sidebar.header("Your shipment")
    vehicle = st.sidebar.selectbox("Vehicle", list(VEHICLE_SPEED_FACTOR),
                                   format_func=lambda v: v.replace("_", " "))
    promise = st.sidebar.slider("Delivery time promised (× normal road time)", 1.2, 3.5, 1.8, 0.1,
                                help="2.0 means the customer is promised twice the normal car driving time.")
    queue = st.sidebar.slider("Waiting time at loading (hours)", 0.0, 6.0, 0.8, 0.1)
    toll = st.sidebar.slider("Waiting time at tolls (hours)", 0.0, 3.0, 0.25, 0.05)
    if st.sidebar.button("🔄 Refresh live data", width="stretch"):
        load_live.clear()
    key = api_key("TOMTOM_API_KEY")
    if not key:
        st.info("TOMTOM_API_KEY is not set: weather is live, traffic is held neutral.")
    weather_key = api_key("OPENWEATHER_API_KEY")
    live, warnings = load_live(key, bool(key), weather_key, bool(weather_key), vehicle, queue, toll)
    for w in warnings:
        if w.startswith("Main weather source unavailable"):
            print(w)  # the backup covers this, so it goes to the server log only
        else:
            st.warning(w)
    if live.empty:
        st.error("No live data available. Check the connection and try Refresh.")
        return
    out = optimize(apply_promise(predict(live), promise))
    sources = set(out["weather_source"])
    if "MET Norway" in sources:
        st.caption("Weather: MET Norway (CC BY 4.0), forecast for the next 6 hours. Visibility is an assumed value.")
    if "OpenWeather" in sources:
        st.caption("Weather: current conditions from OpenWeather.")
    if "unavailable" in sources:
        st.warning("Weather could not be loaded for some roads. Typical values are used there.")
    best = best_routes(out).sort_values("breach_prob", ascending=False)

    worst = best.iloc[0]
    a, b, c = st.columns(3)
    a.metric("Road options checked", len(out))
    b.metric("Corridors at high risk", int((best["breach_prob"] >= 0.65).sum()))
    c.metric("Riskiest corridor", worst["corridor"].replace("-", " → "))
    st.caption(f"Updated {out['dispatch_time'].iloc[0]:%d %b %Y, %H:%M} IST")

    road, cards, map_tab, table, about = st.tabs(["🎬 Live road", "Routes", "Map", "All numbers", "What is this?"])
    with road:
        st.iframe(scene_html(out), height=680)
        st.caption("Rain, wind, fog, clouds and traffic follow the live data, and the light follows "
                   "India time. Scroll over the scene to change the view. The truck's movement is "
                   "an illustration, not GPS tracking.")
    with cards:
        columns = st.columns(2)
        for i, r in enumerate(best.itertuples()):
            count = int((out["corridor"] == r.corridor).sum())
            columns[i % 2].markdown(route_card(r, count), unsafe_allow_html=True)
    with map_tab:
        route_map(out)
    with table:
        st.dataframe(out[["corridor","route","roads","route_km","live_travel_hr","precip_6h","wind_6h","vis_6h","traffic_delay_hr","traffic_source","weather_source","rain_now",
                          "sla_hours","q50","q90","breach_prob","recommended_policy","expected_cost"]],
                     hide_index=True)
    with about:
        st.markdown("""
**Who it is for:** a dispatch planner deciding how to send goods today.

1. Reads **live weather** (OpenWeather or Open-Meteo, with MET Norway as backup) and **live truck traffic** (TomTom) for each route.
2. A machine-learning model estimates the **travel time**.
3. It compares that with the **time promised** to the customer.
4. It suggests the **cheapest sensible action**, counting late penalties.

**Be aware:** the model learned from *synthetic* shipment records, so treat results as a
demonstration, not as real delivery forecasts.
""")

@st.cache_data
def load_data():
    df = pd.read_parquet(DATA_DIR/"trips_features.parquet")
    return df

@st.cache_resource
def load_models():
    from models.predict import load_models as lm
    return lm()

ensure_built()

if st.sidebar.radio("Mode", ["Live", "Simulation"], captions=["Today's conditions", "Test what-if cases"]) == "Live":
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
