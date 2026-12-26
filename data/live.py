"""Live signals: Open-Meteo weather (no key) and TomTom traffic (free API key)."""
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from config import COORDS, CORRIDORS

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
TOMTOM_URL = "https://api.tomtom.com/routing/1/calculateRoute/{}:{}/json"
IST = timezone(timedelta(hours=5, minutes=30))

# National holidays with a fixed date. Movable festivals are not included.
FIXED_HOLIDAYS = {"01-26", "05-01", "08-15", "10-02", "12-25"}


class LiveDataError(RuntimeError):
    """A live source failed. Messages never contain the request URL or API key."""


def _get_json(url, params, source):
    error = ""
    for attempt in range(3):
        if attempt:
            time.sleep(attempt)  # brief outages (e.g. HTTP 503) usually clear quickly
        try:
            r = requests.get(url, params=params, timeout=20)
        except requests.RequestException as e:
            error = type(e).__name__
            continue
        if r.status_code == 200:
            return r.json()
        error = f"HTTP {r.status_code}"
        if r.status_code != 429 and r.status_code < 500:
            break
    raise LiveDataError(f"{source}: {error}")


def _weather_at(lat, lon, now):
    data = _get_json(WEATHER_URL, {
        "latitude": lat, "longitude": lon,
        "hourly": "precipitation,wind_gusts_10m,visibility,temperature_2m",
        "past_days": 1, "forecast_days": 1, "timezone": "Asia/Kolkata",
    }, "Open-Meteo")
    h = pd.DataFrame(data["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    past = h[h["time"] <= now.replace(tzinfo=None)].tail(24)
    last6 = past.tail(6)
    out = {
        "precip_6h": last6["precipitation"].sum(min_count=1),
        "precip_24h": past["precipitation"].sum(min_count=1),
        "wind_6h": last6["wind_gusts_10m"].max(),
        "wind_24h": past["wind_gusts_10m"].max(),
        "vis_6h": last6["visibility"].min() / 1000.0,
        "vis_24h": past["visibility"].min() / 1000.0,
        "temp_2m": past["temperature_2m"].iloc[-1] if len(past) else None,
    }
    if any(pd.isna(v) for v in out.values()):
        raise LiveDataError("Open-Meteo: incomplete weather data")
    return out


def corridor_weather(origin, destination, now):
    """Worst conditions across origin, midpoint and destination."""
    o, d = COORDS[origin], COORDS[destination]
    points = [o, ((o[0] + d[0]) / 2, (o[1] + d[1]) / 2), d]
    w = pd.DataFrame([_weather_at(lat, lon, now) for lat, lon in points])
    worst = w.max()
    worst["vis_6h"] = min(w["vis_6h"].min(), 15.0)  # training range tops out at 15 km
    worst["vis_24h"] = min(w["vis_24h"].min(), 15.0)
    worst["temp_2m"] = w["temp_2m"].mean()
    return worst.to_dict()


def corridor_traffic(origin, destination, api_key):
    o, d = COORDS[origin], COORDS[destination]
    url = TOMTOM_URL.format(f"{o[0]},{o[1]}", f"{d[0]},{d[1]}")
    data = _get_json(url, {
        "key": api_key, "traffic": "true", "travelMode": "truck",
        "computeTravelTimeFor": "all",
    }, "TomTom")
    try:
        s = data["routes"][0]["summary"]
        live = s["travelTimeInSeconds"]
        free = s["noTrafficTravelTimeInSeconds"]
    except (KeyError, IndexError):
        raise LiveDataError("TomTom: unexpected response") from None
    ratio = live / free if free else 1.0
    return {
        "live_travel_hr": live / 3600.0,
        "traffic_delay_hr": max(live - free, 0) / 3600.0,
        # Heuristic: 50% slower than free flow counts as fully congested.
        "hub_congestion": min(max((ratio - 1.0) / 0.5, 0.0), 1.0),
    }


def get_api_key():
    return os.environ.get("TOMTOM_API_KEY", "").strip()


def build_live_shipments(baselines, api_key="", vehicle="14T_truck",
                         loading_queue_hr=0.8, toll_delay_hr=0.25,
                         sla_buffer=1.18, now=None):
    """One shipment per corridor, dispatched now. Returns (df, warnings)."""
    from data.generate_trips import VEHICLE_SPEED_FACTOR, _monsoon_multiplier

    now = now or datetime.now(IST)
    bmap = baselines.set_index("corridor")
    rows, warnings = [], []
    for name, origin, dest, terrain, _ in CORRIDORS:
        try:
            weather = corridor_weather(origin, dest, now)
        except LiveDataError as e:
            warnings.append(f"{name} skipped. {e}")
            continue
        traffic = {"live_travel_hr": None, "traffic_delay_hr": None, "hub_congestion": 0.5}
        source = "neutral (no key)"
        if api_key:
            try:
                traffic = corridor_traffic(origin, dest, api_key)
                source = "TomTom live"
            except LiveDataError as e:
                warnings.append(f"{name}: traffic set to neutral. {e}")
                source = "neutral (error)"
        base = bmap.loc[name]
        rows.append({
            "shipment_id": f"LIVE-{name}", "corridor": name,
            "dispatch_time": now.replace(tzinfo=None), "vehicle_type": vehicle,
            "distance_km": float(base["distance_km"]),
            "base_duration_hr": float(base["base_duration_hr"]),
            "sla_hours": float(base["base_duration_hr"]) * sla_buffer / VEHICLE_SPEED_FACTOR[vehicle],
            "loading_queue_hr": loading_queue_hr, "toll_delay_hr": toll_delay_hr,
            "overnight_penalty_hr": 2.0 if now.hour >= 18 else 0.0,
            "monsoon_mult": _monsoon_multiplier(now.month, terrain),
            "festival_mult": 1.0,
            "is_holiday": int(now.strftime("%m-%d") in FIXED_HOLIDAYS),
            "hour": now.hour, "dow": now.weekday(), "month": now.month,
            "is_weekend": int(now.weekday() >= 5),
            **weather, **traffic,
            "hub_cong_12h": traffic["hub_congestion"], "traffic_source": source,
        })
    return pd.DataFrame(rows), warnings


def apply_promise(predicted, promise_factor):
    """Judge predicted arrival times against the delivery time promised to the customer.

    The model predicts with the SLA range it was trained on; the promise is applied
    afterwards, so changing it does not change the predicted travel time.
    """
    from optimization.monte_carlo import sample_arrivals

    out = predicted.copy()
    out["sla_hours"] = out["base_duration_hr"] * promise_factor
    samples = sample_arrivals(out["q50"].values, out["q90"].values, out["q99"].values)
    out["breach_prob"] = (samples > out["sla_hours"].values[:, None]).mean(axis=1)
    return out
