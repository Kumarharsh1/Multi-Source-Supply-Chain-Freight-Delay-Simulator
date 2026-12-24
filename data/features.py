"""Feature engineering: calendar, network shocks, point-in-time weather windows."""
import numpy as np
import pandas as pd

INDIAN_HOLIDAYS = set([
    "2023-01-26","2023-03-08","2023-03-30","2023-04-07","2023-04-14","2023-04-22",
    "2023-05-01","2023-06-29","2023-08-15","2023-08-30","2023-09-19","2023-10-02",
    "2023-10-24","2023-11-12","2023-11-27","2023-12-25",
    "2024-01-26","2024-03-08","2024-03-25","2024-04-11","2024-04-17","2024-04-21",
    "2024-05-01","2024-06-17","2024-08-15","2024-08-26","2024-09-07","2024-10-02",
    "2024-10-12","2024-11-01","2024-11-15","2024-12-25",
])

FESTIVAL_WINDOWS = [
    ("2023-10-15","2023-11-15","Diwali",1.6),
    ("2023-09-25","2023-10-10","DurgaPuja",1.4),
    ("2024-10-20","2024-11-20","Diwali",1.6),
    ("2024-10-01","2024-10-15","DurgaPuja",1.4),
]


def add_calendar_features(df):
    df = df.copy()
    df["dispatch_time"] = pd.to_datetime(df["dispatch_time"])
    df["hour"] = df["dispatch_time"].dt.hour
    df["dow"] = df["dispatch_time"].dt.dayofweek
    df["month"] = df["dispatch_time"].dt.month
    df["is_weekend"] = (df["dow"] >= 5).astype(int)
    df["is_holiday"] = df["dispatch_time"].dt.strftime("%Y-%m-%d").isin(INDIAN_HOLIDAYS).astype(int)
    # festival
    fest_mult = np.ones(len(df))
    fest_name = [None]*len(df)
    for s,e,name,sev in FESTIVAL_WINDOWS:
        mask = (df["dispatch_time"] >= pd.Timestamp(s)) & (df["dispatch_time"] <= pd.Timestamp(e))
        fest_mult = np.where(mask, sev, fest_mult)
        for i in df.index[mask]:
            fest_name[i] = name
    df["festival_mult"] = fest_mult
    df["festival_name"] = fest_name
    return df


def add_hub_congestion(df):
    """Rolling 12-hour shipment density at each transit hub (synthetic per corridor)."""
    df = df.copy()
    df = df.sort_values("dispatch_time").reset_index(drop=True)
    # synthetic: congestion = rolling count normalized
    # We'll compute per-corridor rolling 12h count
    df["hub_cong_12h"] = 0.0
    for corr, g in df.groupby("corridor"):
        idx = g.index
        # rolling count of shipments in last 12h
        s = g.set_index("dispatch_time").sort_index()
        rolling = s["shipment_id"].rolling("12h").count() if "shipment_id" in s.columns else pd.Series(1, index=s.index)
        # normalize 0-1
        vals = rolling.values
        mn, mx = vals.min(), vals.max()
        norm = (vals - mn)/(mx - mn + 1e-9)
        df.loc[idx, "hub_cong_12h"] = norm
    df["hub_cong_12h"] = df["hub_cong_12h"].fillna(0.5).clip(0,1)
    if "hub_congestion" in df.columns:
        df["hub_congestion"] = df[["hub_congestion","hub_cong_12h"]].mean(axis=1)
    else:
        df["hub_congestion"] = df["hub_cong_12h"]
    return df


def add_weather_windows(df):
    """Ensure 6h and 24h weather windows exist (point-in-time)."""
    df = df.copy()
    if "precip_24h" not in df.columns:
        df["precip_24h"] = df["precip_6h"] * np.random.default_rng(1).uniform(0.8, 1.4, len(df))
    if "wind_24h" not in df.columns:
        df["wind_24h"] = df["wind_6h"] * np.random.default_rng(2).uniform(0.9, 1.3, len(df))
    if "vis_24h" not in df.columns:
        df["vis_24h"] = df["vis_6h"] * np.random.default_rng(3).uniform(0.9, 1.1, len(df))
    if "temp_2m" not in df.columns:
        df["temp_2m"] = np.random.default_rng(4).normal(28, 6, len(df))
    return df


def build_features(df):
    df = add_calendar_features(df)
    df = add_hub_congestion(df)
    df = add_weather_windows(df)
    return df


if __name__ == "__main__":
    import sys
    sys.path.insert(0, ".")
    from data.generate_trips import generate_trips
    df = generate_trips(1000)
    df = build_features(df)
    print(df.columns.tolist())
    print(df.head(3))
