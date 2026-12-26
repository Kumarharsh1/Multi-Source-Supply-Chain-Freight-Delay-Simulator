"""Open-Meteo weather ingestion along route midpoints (historical + forecast)."""
import time
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
import requests
from config import COORDS, CACHE_DIR

OPEN_METEO = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FC = "https://api.open-meteo.com/v1/forecast"

CACHE_FILE = CACHE_DIR / "weather_cache.json"


def _load_cache():
    if CACHE_FILE.exists():
        try:
            import json
            return json.loads(CACHE_FILE.read_text())
        except Exception:
            return {}
    return {}


def _save_cache(c):
    import json
    CACHE_FILE.write_text(json.dumps(c))


def _midpoint(origin, dest):
    o = COORDS[origin]; d = COORDS[dest]
    return (o[0]+d[0])/2, (o[1]+d[1])/2


def fetch_weather_for_corridor(origin, dest, start_date, end_date):
    lat, lon = _midpoint(origin, dest)
    key = f"{lat:.3f},{lon:.3f},{start_date},{end_date}"
    cache = _load_cache()
    if key in cache:
        return cache[key]
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start_date, "end_date": end_date,
        "hourly": "precipitation,wind_gusts_10m,visibility,temperature_2m",
        "timezone": "Asia/Kolkata",
    }
    try:
        r = requests.get(OPEN_METEO, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        hourly = data["hourly"]
        df = pd.DataFrame({
            "time": pd.to_datetime(hourly["time"]),
            "precip": hourly["precipitation"],
            "wind_gust": hourly["wind_gusts_10m"],
            "visibility": hourly["visibility"],
            "temp": hourly["temperature_2m"],
        })
        df["time"] = df["time"].astype(str)
        res = df.to_dict("records")
        cache[key] = {"lat": lat, "lon": lon, "rows": res}
        _save_cache(cache)
        time.sleep(0.5)
        return cache[key]
    except Exception as e:
        print("weather fetch failed:", e)
        return None


if __name__ == "__main__":
    # demo fetch one corridor
    r = fetch_weather_for_corridor("Bhiwandi", "Delhi", "2023-01-01", "2023-01-03")
    print(r is not None, len(r["rows"]) if r else 0)
