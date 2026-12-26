"""Live signals: weather (OpenWeather, Open-Meteo or MET Norway) and TomTom traffic."""
import os
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from config import COORDS, CORRIDORS

WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
BACKUP_WEATHER_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
# MET Norway requires callers to identify themselves
USER_AGENT = "freight-delay-simulator github.com/Kumarharsh1/Multi-Source-Supply-Chain-Freight-Delay-Simulator"
OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"
WEATHER_TTL = 3600  # weather is reused for an hour to stay within free limits
NO_WEATHER = {"precip_6h": 0.0, "precip_24h": 0.0, "wind_6h": 15.0, "wind_24h": 18.0,
              "vis_6h": 8.0, "vis_24h": 8.0, "temp_2m": 25.0, "rain_now": 0.0, "cloud": 0.0}
_weather_cache = {}
TOMTOM_URL = "https://api.tomtom.com/routing/1/calculateRoute/{}:{}/json"
IST = timezone(timedelta(hours=5, minutes=30))

# National holidays with a fixed date. Movable festivals are not included.
FIXED_HOLIDAYS = {"01-26", "05-01", "08-15", "10-02", "12-25"}


class LiveDataError(RuntimeError):
    """A live source failed. Messages never contain the request URL or API key."""


def _get_json(url, params, source, timeout=20, headers=None):
    error = ""
    for attempt in range(3):
        if attempt:
            time.sleep(attempt)  # brief outages (e.g. HTTP 503) usually clear quickly
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=headers)
        except requests.RequestException as e:
            error = type(e).__name__
            continue
        if r.status_code == 200:
            return r.json()
        error = f"HTTP {r.status_code}"
        if r.status_code < 500:  # repeating a refused or rate-limited call only makes it worse
            break
    raise LiveDataError(f"{source}: {error}")


def _summarise_weather(hourly, now):
    h = pd.DataFrame(hourly)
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
        "rain_now": past["precipitation"].iloc[-1] if len(past) else None,
        "cloud": past["cloud_cover"].iloc[-1] if len(past) else None,
    }
    if any(pd.isna(v) for v in out.values()):
        raise LiveDataError("Open-Meteo: incomplete weather data")
    return out


def _open_meteo(points, now):
    """All points in a single request."""
    data = _get_json(WEATHER_URL, {
        "latitude": ",".join(f"{lat:.2f}" for lat, _ in points),
        "longitude": ",".join(f"{lon:.2f}" for _, lon in points),
        "hourly": "precipitation,wind_gusts_10m,visibility,temperature_2m,cloud_cover",
        "past_days": 1, "forecast_days": 1, "timezone": "Asia/Kolkata",
    }, "Open-Meteo", timeout=40)
    places = data if isinstance(data, list) else [data]
    return [{**_summarise_weather(p["hourly"], now), "source": "Open-Meteo"} for p in places]


def _met_norway(point):
    """Backup source: forecast for the coming hours. It has no visibility or gust data."""
    data = _get_json(BACKUP_WEATHER_URL, {"lat": f"{point[0]:.2f}", "lon": f"{point[1]:.2f}"},
                     "MET Norway", headers={"User-Agent": USER_AGENT})
    try:
        now_block = data["properties"]["timeseries"][0]["data"]
        wind = now_block["instant"]["details"]["wind_speed"] * 3.6  # m/s to km/h
        temp = now_block["instant"]["details"]["air_temperature"]
        cloud = now_block["instant"]["details"].get("cloud_area_fraction", 0.0)
        rain = now_block["next_6_hours"]["details"]["precipitation_amount"]
        rain_now = now_block.get("next_1_hours", {}).get("details", {}).get("precipitation_amount", rain / 6)
    except (KeyError, IndexError):
        raise LiveDataError("MET Norway: unexpected response") from None
    return {"precip_6h": rain, "precip_24h": rain * 4, "wind_6h": wind, "wind_24h": wind,
            "vis_6h": NO_WEATHER["vis_6h"], "vis_24h": NO_WEATHER["vis_24h"], "temp_2m": temp,
            "rain_now": rain_now, "cloud": cloud, "source": "MET Norway"}


def _openweather(point, api_key):
    """Current conditions. Gusts and rain are only reported when present."""
    data = _get_json(OPENWEATHER_URL, {
        "lat": f"{point[0]:.2f}", "lon": f"{point[1]:.2f}", "appid": api_key, "units": "metric",
    }, "OpenWeather")
    try:
        wind = data["wind"].get("gust", data["wind"]["speed"]) * 3.6  # m/s to km/h
        visibility = data.get("visibility", 10000) / 1000.0
        temp = data["main"]["temp"]
    except (KeyError, TypeError):
        raise LiveDataError("OpenWeather: unexpected response") from None
    rain = data.get("rain", {}).get("1h", 0.0)
    # the model expects 6 and 24 hour totals; these are estimates from the current rate
    return {"precip_6h": rain * 6, "precip_24h": rain * 24, "wind_6h": wind, "wind_24h": wind,
            "vis_6h": visibility, "vis_24h": visibility, "temp_2m": temp,
            "rain_now": rain, "cloud": data.get("clouds", {}).get("all", 0.0),
            "source": "OpenWeather"}


def fetch_weather(points, now, api_key=""):
    """Weather for each (lat, lon). Returns (results, warnings); a result may be None."""
    keys = [(round(lat, 2), round(lon, 2)) for lat, lon in points]
    stamp = time.time()
    missing = sorted({k for k in keys
                      if k not in _weather_cache or stamp - _weather_cache[k][0] > WEATHER_TTL})
    warnings = []
    if missing and api_key:
        try:
            for key in missing:
                _weather_cache[key] = (stamp, _openweather(key, api_key))
            missing = []
        except LiveDataError as e:
            warnings.append(f"OpenWeather unavailable ({e}). Using another source.")
            missing = [k for k in missing
                       if k not in _weather_cache or stamp - _weather_cache[k][0] > WEATHER_TTL]
    if missing:
        try:
            for key, result in zip(missing, _open_meteo(missing, now)):
                _weather_cache[key] = (stamp, result)
        except LiveDataError as e:
            warnings.append(f"Main weather source unavailable ({e}). Using the backup.")
            for key in missing:
                try:
                    _weather_cache[key] = (stamp, _met_norway(key))
                except LiveDataError as backup_error:
                    warnings.append(f"Backup weather also unavailable ({backup_error}).")
                    break
    fresh = {k: v for k, (t, v) in _weather_cache.items() if stamp - t <= WEATHER_TTL}
    return [fresh.get(k) for k in keys], warnings


def worst_weather(results):
    """Worst conditions among the points of one road."""
    found = [r for r in results if r]
    if not found:
        return {**NO_WEATHER, "weather_source": "unavailable"}
    w = pd.DataFrame(found)
    source = w.pop("source").iloc[0]
    worst = w.max()
    worst["vis_6h"] = min(w["vis_6h"].min(), 15.0)  # training range tops out at 15 km
    worst["vis_24h"] = min(w["vis_24h"].min(), 15.0)
    worst["temp_2m"] = w["temp_2m"].mean()
    return {**worst.to_dict(), "weather_source": source}


def road_names(instructions, total_m, count=3):
    """Road numbers covering the most distance, e.g. 'NH48, NE4'."""
    covered = {}
    ends = [i["routeOffsetInMeters"] for i in instructions[1:]] + [total_m]
    for step, end in zip(instructions, ends):
        numbers = step.get("roadNumbers")
        if numbers:
            covered[numbers[0]] = covered.get(numbers[0], 0) + end - step["routeOffsetInMeters"]
    top = sorted(covered, key=covered.get, reverse=True)[:count]
    return ", ".join(top)


def corridor_routes(origin, destination, api_key):
    """Up to three truck routes between two cities, each with live traffic."""
    o, d = COORDS[origin], COORDS[destination]
    url = TOMTOM_URL.format(f"{o[0]},{o[1]}", f"{d[0]},{d[1]}")
    data = _get_json(url, {
        "key": api_key, "traffic": "true", "travelMode": "truck",
        "computeTravelTimeFor": "all", "maxAlternatives": 2,
        "instructionsType": "text", "language": "en-GB",
    }, "TomTom", timeout=40)
    routes = []
    try:
        for route in data["routes"]:
            s = route["summary"]
            live = s["travelTimeInSeconds"]
            free = s["noTrafficTravelTimeInSeconds"]
            points = [(p["latitude"], p["longitude"]) for leg in route["legs"] for p in leg["points"]]
            ratio = live / free if free else 1.0
            routes.append({
                "roads": road_names(route.get("guidance", {}).get("instructions", []), s["lengthInMeters"]),
                "route_km": s["lengthInMeters"] / 1000.0,
                "free_hr": free / 3600.0,
                "live_travel_hr": live / 3600.0,
                "traffic_delay_hr": max(live - free, 0) / 3600.0,
                # Heuristic: 50% slower than free flow counts as fully congested.
                "hub_congestion": min(max((ratio - 1.0) / 0.5, 0.0), 1.0),
                "path": points,
            })
    except (KeyError, IndexError):
        raise LiveDataError("TomTom: unexpected response") from None
    if not routes or not routes[0]["path"]:
        raise LiveDataError("TomTom: no route returned")
    return routes


def _straight_route(origin, destination):
    o, d = COORDS[origin], COORDS[destination]
    mid = ((o[0] + d[0]) / 2, (o[1] + d[1]) / 2)
    return {"roads": "", "route_km": None, "free_hr": None, "live_travel_hr": None,
            "traffic_delay_hr": None, "hub_congestion": 0.5, "path": [o, mid, d]}


def _sample(path, n):
    """n points spread evenly through a path, always keeping both ends."""
    if len(path) <= n:
        return list(path)
    return [path[round(i * (len(path) - 1) / (n - 1))] for i in range(n)]


def get_api_key(name="TOMTOM_API_KEY"):
    return os.environ.get(name, "").strip()


def build_live_shipments(baselines, api_key="", vehicle="14T_truck",
                         loading_queue_hr=0.8, toll_delay_hr=0.25,
                         sla_buffer=1.18, now=None, weather_key=""):
    """One row per route option of each corridor, dispatched now. Returns (df, warnings)."""
    from data.generate_trips import VEHICLE_SPEED_FACTOR, _monsoon_multiplier

    now = now or datetime.now(IST)
    bmap = baselines.set_index("corridor")
    rows, warnings, plans = [], [], []
    for name, origin, dest, terrain, _ in CORRIDORS:
        options, source = [_straight_route(origin, dest)], "neutral (no key)"
        if api_key:
            try:
                options, source = corridor_routes(origin, dest, api_key), "TomTom live"
            except LiveDataError as e:
                warnings.append(f"{name}: traffic set to neutral. {e}")
                source = "neutral (error)"
        plans.append((name, terrain, options, source))

    # one weather lookup for every road: origin, middle and destination
    points = [p for plan in plans for option in plan[2] for p in _sample(option["path"], 3)]
    weather_points, weather_warnings = fetch_weather(points, now, weather_key)
    warnings += weather_warnings
    found = iter(weather_points)
    for name, terrain, options, source in plans:
        base = bmap.loc[name]
        first = options[0]
        for i, option in enumerate(options):
            weather = worst_weather([next(found) for _ in _sample(option["path"], 3)])
            # scale the corridor baseline so longer alternatives count as longer
            km_ratio = option["route_km"] / first["route_km"] if option["route_km"] else 1.0
            time_ratio = option["free_hr"] / first["free_hr"] if option["free_hr"] else 1.0
            duration = float(base["base_duration_hr"]) * time_ratio
            rows.append({
                "shipment_id": f"LIVE-{name}-{'ABC'[i]}", "corridor": name,
                "route": "ABC"[i], "roads": option["roads"],
                "route_km": option["route_km"], "path": _sample(option["path"], 150),
                "dispatch_time": now.replace(tzinfo=None), "vehicle_type": vehicle,
                "distance_km": float(base["distance_km"]) * km_ratio,
                "base_duration_hr": duration,
                "corridor_base_hr": float(base["base_duration_hr"]),
                "sla_hours": duration * sla_buffer / VEHICLE_SPEED_FACTOR[vehicle],
                "loading_queue_hr": loading_queue_hr, "toll_delay_hr": toll_delay_hr,
                "overnight_penalty_hr": 2.0 if now.hour >= 18 else 0.0,
                "monsoon_mult": _monsoon_multiplier(now.month, terrain),
                "festival_mult": 1.0,
                "is_holiday": int(now.strftime("%m-%d") in FIXED_HOLIDAYS),
                "hour": now.hour, "dow": now.weekday(), "month": now.month,
                "is_weekend": int(now.weekday() >= 5),
                **weather,
                "live_travel_hr": option["live_travel_hr"],
                "traffic_delay_hr": option["traffic_delay_hr"],
                "hub_congestion": option["hub_congestion"],
                "hub_cong_12h": option["hub_congestion"], "traffic_source": source,
            })
    return pd.DataFrame(rows), warnings


def best_routes(df):
    """The quickest route right now for each corridor."""
    ordered = df.sort_values(["corridor", "live_travel_hr", "route"])
    return ordered.groupby("corridor", sort=False).head(1)


def apply_promise(predicted, promise_factor):
    """Judge predicted arrival times against the delivery time promised to the customer.

    The model predicts with the SLA range it was trained on; the promise is applied
    afterwards, so changing it does not change the predicted travel time.
    """
    from optimization.monte_carlo import sample_arrivals

    out = predicted.copy()
    base = "corridor_base_hr" if "corridor_base_hr" in out.columns else "base_duration_hr"
    out["sla_hours"] = out[base] * promise_factor
    samples = sample_arrivals(out["q50"].values, out["q90"].values, out["q99"].values)
    out["breach_prob"] = (samples > out["sla_hours"].values[:, None]).mean(axis=1)
    return out
