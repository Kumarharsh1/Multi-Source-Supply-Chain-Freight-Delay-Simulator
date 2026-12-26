"""Synthetic shipment log generation over a 2-year window."""
import random
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from datetime import timedelta
from config import CORRIDORS, RANDOM_SEED, DATA_DIR

rng = np.random.default_rng(RANDOM_SEED)
random.seed(RANDOM_SEED)

VEHICLE_TYPES = ["14T_truck", "20T_truck", "container", "reefer"]
VEHICLE_SPEED_FACTOR = {"14T_truck": 1.0, "20T_truck": 0.92, "container": 0.88, "reefer": 0.9}

FESTIVAL_WINDOWS = [
    # (start, end, name, severity)
    ("2023-10-15", "2023-11-15", "Diwali", 1.6),
    ("2023-09-25", "2023-10-10", "Durga Puja", 1.4),
    ("2024-10-20", "2024-11-20", "Diwali", 1.6),
    ("2024-10-01", "2024-10-15", "Durga Puja", 1.4),
    ("2023-08-15", "2023-08-16", "Independence Day", 1.2),
    ("2024-08-15", "2024-08-16", "Independence Day", 1.2),
]

INDIAN_HOLIDAYS = [
    "2023-01-26","2023-03-08","2023-03-30","2023-04-07","2023-04-14","2023-04-22",
    "2023-05-01","2023-06-29","2023-08-15","2023-08-30","2023-09-19","2023-10-02",
    "2023-10-24","2023-11-12","2023-11-27","2023-12-25",
    "2024-01-26","2024-03-08","2024-03-25","2024-04-11","2024-04-17","2024-04-21",
    "2024-05-01","2024-06-17","2024-08-15","2024-08-26","2024-09-07","2024-10-02",
    "2024-10-12","2024-11-01","2024-11-15","2024-12-25",
]


def _is_holiday(d):
    return d.strftime("%Y-%m-%d") in INDIAN_HOLIDAYS


def _festival_multiplier(d):
    for s, e, name, sev in FESTIVAL_WINDOWS:
        if pd.Timestamp(s) <= pd.Timestamp(d) <= pd.Timestamp(e):
            return sev, name
    return 1.0, None


def _monsoon_multiplier(month, terrain):
    # June-September monsoon; hilly/coastal worse
    if month in (6,7,8,9):
        base = 1.25
        if terrain in ("hilly","coastal"):
            base = 1.45
        return base
    return 1.0


def generate_trips(n=22000, start="2023-01-01", end="2024-12-31"):
    from data.corridors import build_corridor_baselines
    baselines = build_corridor_baselines()
    bmap = {r["corridor"]: r for _, r in baselines.iterrows()}

    start_dt = pd.Timestamp(start); end_dt = pd.Timestamp(end)
    span_days = (end_dt - start_dt).days

    rows = []
    for i in range(n):
        corr = random.choice([c[0] for c in CORRIDORS])
        b = bmap[corr]
        origin = b["origin"]; dest = b["destination"]; terrain = b["terrain"]
        base_dist = float(b["distance_km"])
        base_dur = float(b["base_duration_hr"])

        # dispatch time
        day_offset = random.randint(0, span_days)
        dispatch = start_dt + timedelta(days=day_offset)
        # dispatch hour: peaks morning/evening
        hour = int(np.clip(rng.normal(9, 4), 0, 23)) if random.random() < 0.6 else int(np.clip(rng.normal(17, 3), 0, 23))
        dispatch = dispatch.replace(hour=hour, minute=random.choice([0,15,30,45]))
        dispatch_ts = dispatch

        vehicle = random.choice(VEHICLE_TYPES)
        vf = VEHICLE_SPEED_FACTOR[vehicle]

        # promised SLA: base duration + buffer (10-25%)
        sla_buffer = rng.uniform(1.10, 1.25)
        sla_hours = base_dur * sla_buffer / vf

        # structural delays
        loading_queue = rng.exponential(1.5) if random.random() < 0.55 else 0.0
        toll_delay = rng.exponential(0.6) if random.random() < 0.4 else 0.0
        # overnight penalty if dispatch evening
        overnight = 2.0 if dispatch.hour >= 18 else 0.0

        monsoon = _monsoon_multiplier(dispatch.month, terrain)
        fest_mult, fest_name = _festival_multiplier(dispatch.date())
        holiday = _is_holiday(dispatch.date())

        # hub congestion index (synthetic rolling density)
        hub_cong = float(np.clip(rng.normal(0.5, 0.2), 0, 1))

        # weather placeholders (filled later by weather module); use synthetic here
        precip_6h = float(np.clip(rng.exponential(2.0), 0, 40))
        wind_6h = float(np.clip(rng.normal(15, 8), 0, 60))
        vis_6h = float(np.clip(rng.normal(8, 3), 0.5, 15))

        # actual transit time
        base_travel = base_dur / vf
        weather_slow = 1.0 + (precip_6h/40.0)*0.25 + (wind_6h/60.0)*0.15
        if vis_6h < 3:
            weather_slow += 0.2
        delay = (loading_queue + toll_delay + overnight) * fest_mult * monsoon
        delay *= (1 + 0.4*hub_cong)
        delay *= weather_slow
        # heavy tail
        if random.random() < 0.06:
            delay += rng.exponential(12.0)
        actual_hours = base_travel * monsoon * weather_slow + delay

        breach = 1 if actual_hours > sla_hours else 0
        breach_hours = max(0.0, actual_hours - sla_hours)

        rows.append({
            "shipment_id": f"SHP{i:06d}",
            "corridor": corr,
            "origin": origin,
            "destination": dest,
            "terrain": terrain,
            "dispatch_time": dispatch_ts,
            "vehicle_type": vehicle,
            "distance_km": round(base_dist, 1),
            "base_duration_hr": round(base_dur, 2),
            "sla_hours": round(sla_hours, 2),
            "loading_queue_hr": round(loading_queue, 2),
            "toll_delay_hr": round(toll_delay, 2),
            "overnight_penalty_hr": overnight,
            "monsoon_mult": round(monsoon, 2),
            "festival_mult": round(fest_mult, 2),
            "festival_name": fest_name,
            "is_holiday": int(holiday),
            "hub_congestion": round(hub_cong, 3),
            "precip_6h": round(precip_6h, 2),
            "wind_6h": round(wind_6h, 2),
            "vis_6h": round(vis_6h, 2),
            "actual_hours": round(actual_hours, 2),
            "sla_breach": breach,
            "breach_hours": round(breach_hours, 2),
        })

    df = pd.DataFrame(rows)
    df["dispatch_time"] = pd.to_datetime(df["dispatch_time"])
    df = df.sort_values("dispatch_time").reset_index(drop=True)
    return df


def save_trips(df, name="trips.parquet"):
    path = DATA_DIR / name
    df.to_parquet(path, index=False)
    print("saved", path, len(df))


if __name__ == "__main__":
    df = generate_trips()
    save_trips(df)
    print(df.head())
    print("breach rate", df["sla_breach"].mean())
