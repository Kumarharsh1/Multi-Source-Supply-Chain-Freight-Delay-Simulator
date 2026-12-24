"""Corridor synthesis: OSRM baseline distance/duration + synthetic legs."""
import json, time, random
import numpy as np
import pandas as pd
import requests
from pathlib import Path
from config import COORDS, CORRIDORS, HUBS, RANDOM_SEED, CACHE_DIR

OSRM_BASE = "https://router.project-osrm.org"
CACHE_FILE = CACHE_DIR / "osrm_cache.json"


def _load_cache():
    if CACHE_FILE.exists():
        try:
            return json.loads(CACHE_FILE.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(c):
    CACHE_FILE.write_text(json.dumps(c))


def osrm_route(lat1, lon1, lat2, lon2):
    """Return (distance_km, duration_hr, coords_list) from OSRM or fallback."""
    key = f"{lat1},{lon1}-{lat2},{lon2}"
    cache = _load_cache()
    if key in cache:
        return cache[key]
    url = f"{OSRM_BASE}/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson"
    try:
        r = requests.get(url, timeout=20)
        r.raise_for_status()
        d = r.json()
        route = d["routes"][0]
        dist_km = route["distance"] / 1000.0
        dur_hr = route["duration"] / 3600.0
        coords = route["geometry"]["coordinates"]
        res = (dist_km, dur_hr, coords)
    except Exception:
        # fallback haversine
        import math
        R = 6371.0
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1))*math.cos(math.radians(lat2))*math.sin(dlon/2)**2
        c = 2*math.atan2(math.sqrt(a), math.sqrt(1-a))
        dist_km = R*c*1.35
        dur_hr = dist_km / 45.0
        res = (dist_km, dur_hr, [])
    cache[key] = res
    _save_cache(cache)
    time.sleep(0.3)
    return res


def build_corridor_baselines():
    rows = []
    for name, origin, dest, terrain, cong in CORRIDORS:
        o = COORDS[origin]; d = COORDS[dest]
        dist, dur, coords = osrm_route(o[0], o[1], d[0], d[1])
        rows.append({
            "corridor": name, "origin": origin, "destination": dest,
            "terrain": terrain, "congestion_profile": cong,
            "distance_km": round(dist, 1), "base_duration_hr": round(dur, 2),
            "origin_lat": o[0], "origin_lon": o[1],
            "dest_lat": d[0], "dest_lon": d[1],
            "waypoints": coords,
        })
    df = pd.DataFrame(rows)
    df.to_csv(DATA_DIR if False else None, index=False) if False else None
    return df


if __name__ == "__main__":
    df = build_corridor_baselines()
    print(df[["corridor", "distance_km", "base_duration_hr"]])
