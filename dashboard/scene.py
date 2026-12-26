"""Animated 3D road scene (Three.js) driven by the live data of each route."""
import json
from pathlib import Path

import pandas as pd

from data.live import best_routes

TEMPLATE = Path(__file__).with_name("scene.html")


def _num(value):
    return None if pd.isna(value) else round(float(value), 3)


def scene_html(out):
    routes = [{
        "name": name, "options": [{
            "id": r.route, "roads": r.roads, "km": _num(r.route_km), "drive": _num(r.live_travel_hr),
            "late": _num(r.breach_prob), "expected": _num(r.q50), "promised": _num(r.sla_hours),
            "precip": _num(r.precip_6h), "wind": _num(r.wind_6h), "visibility": _num(r.vis_6h),
            "weather": r.weather_source,
            "delay": _num(r.traffic_delay_hr), "congestion": _num(r.hub_congestion),
        } for r in group.sort_values("route").itertuples()],
        "best": best_routes(group)["route"].iloc[0],
    } for name, group in out.groupby("corridor", sort=False)]
    data = {"hour": int(out["dispatch_time"].iloc[0].hour), "routes": routes}
    return TEMPLATE.read_text(encoding="utf-8").replace("__DATA__", json.dumps(data))
