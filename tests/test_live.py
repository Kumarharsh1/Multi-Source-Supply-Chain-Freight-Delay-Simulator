"""Offline tests: HTTP calls are replaced with fake responses."""
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
import requests

from config import CORRIDORS
from data import live

NOW = datetime(2026, 12, 25, 20, 0, tzinfo=live.IST)


class Resp:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def json(self):
        return self.data


def fake_get(url, params=None, timeout=None, headers=None):
    if "open-meteo" in url:
        times = pd.date_range("2026-12-24", periods=48, freq="h").strftime("%Y-%m-%dT%H:%M")
        place = {"hourly": {
            "time": list(times), "precipitation": [1.0] * 48,
            "wind_gusts_10m": [20.0] * 48, "visibility": [24000.0] * 48,
            "temperature_2m": [22.0] * 48, "cloud_cover": [40.0] * 48}}
        count = len(params["latitude"].split(","))
        return Resp([place] * count if count > 1 else place)
    start, end = url.split("calculateRoute/")[1].split("/")[0].split(":")
    a, b = ([float(x) for x in p.split(",")] for p in (start, end))

    def route(bend, seconds, road):
        mid = {"latitude": (a[0] + b[0]) / 2 + bend, "longitude": (a[1] + b[1]) / 2 - bend}
        return {
            "summary": {"lengthInMeters": 500000 + int(bend * 50000), "travelTimeInSeconds": seconds,
                        "noTrafficTravelTimeInSeconds": 10000},
            "legs": [{"points": [{"latitude": a[0], "longitude": a[1]}, mid,
                                 {"latitude": b[0], "longitude": b[1]}]}],
            "guidance": {"instructions": [{"routeOffsetInMeters": 0, "roadNumbers": [road]},
                                          {"routeOffsetInMeters": 400000}]},
        }

    return Resp({"routes": [route(0, 12500, "NH48"), route(1.2, 13500, "NH52")]})


@pytest.fixture(autouse=True)
def empty_weather_cache():
    live._weather_cache.clear()


def baselines():
    return pd.DataFrame([{"corridor": c[0], "distance_km": 500.0, "base_duration_hr": 10.0}
                         for c in CORRIDORS])


def test_live_rows(monkeypatch):
    monkeypatch.setattr(live.requests, "get", fake_get)
    df, warnings = live.build_live_shipments(baselines(), "k", now=NOW)
    assert not warnings and len(df) == 2 * len(CORRIDORS)
    assert list(df["roads"][:2]) == ["NH48", "NH52"]
    assert len(live.best_routes(df)) == len(CORRIDORS)
    assert live.apply_promise(df.assign(q50=1.0, q90=2.0, q99=3.0), 2.0)["sla_hours"].nunique() == 1
    row = df.iloc[0]
    assert row["precip_6h"] == 6.0 and row["precip_24h"] == 24.0
    assert row["vis_6h"] == 15.0 and row["cloud"] == 40.0
    assert row["hub_congestion"] == pytest.approx(0.5)
    assert row["is_holiday"] == 1 and row["overnight_penalty_hr"] == 2.0


def test_errors_do_not_leak_key(monkeypatch):
    def boom(url, params=None, timeout=None, headers=None):
        if "tomtom" in url:
            raise requests.ConnectionError(f"{url}?key=SECRET")
        return fake_get(url, params)

    monkeypatch.setattr(live.requests, "get", boom)
    df, warnings = live.build_live_shipments(baselines(), "SECRET", now=NOW)
    assert len(df) == len(CORRIDORS) and warnings
    assert "SECRET" not in " ".join(warnings)


def test_promise_changes_risk_not_prediction():
    df = pd.DataFrame({"base_duration_hr": [10.0], "q50": [15.0], "q90": [18.0], "q99": [22.0]})
    tight, loose = live.apply_promise(df, 1.2), live.apply_promise(df, 2.3)
    assert tight["breach_prob"][0] > 0.9 and loose["breach_prob"][0] < 0.05
    assert tight["q50"][0] == loose["q50"][0]


def test_temporary_error_is_retried(monkeypatch):
    calls = []

    def flaky(url, params=None, timeout=None, headers=None):
        calls.append(url)
        return Resp({}, 503) if len(calls) == 1 else fake_get(url, params)

    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    monkeypatch.setattr(live.requests, "get", flaky)
    df, warnings = live.build_live_shipments(baselines(), now=NOW)
    assert not warnings and len(df) == len(CORRIDORS)


def test_rate_limit_uses_backup_weather(monkeypatch):
    calls = []

    def limited(url, params=None, timeout=None, headers=None):
        calls.append(url)
        if "open-meteo" in url:
            return Resp({}, 429)
        assert headers["User-Agent"]
        return Resp({"properties": {"timeseries": [{"data": {
            "instant": {"details": {"wind_speed": 5.0, "air_temperature": 20.0}},
            "next_6_hours": {"details": {"precipitation_amount": 2.0}}}}]}})

    monkeypatch.setattr(live.requests, "get", limited)
    df, warnings = live.build_live_shipments(baselines(), now=NOW)
    assert len(df) == len(CORRIDORS) and len(warnings) == 1
    assert set(df["weather_source"]) == {"MET Norway"}
    assert df["wind_6h"].iloc[0] == pytest.approx(18.0)
    assert sum("open-meteo" in c for c in calls) == 1


def test_no_weather_still_shows_routes(monkeypatch):
    monkeypatch.setattr(live.time, "sleep", lambda s: None)
    monkeypatch.setattr(live.requests, "get", lambda *a, **k: Resp({}, 500))
    df, warnings = live.build_live_shipments(baselines(), now=NOW)
    assert len(df) == len(CORRIDORS) and len(warnings) == 2
    assert set(df["weather_source"]) == {"unavailable"}


def test_openweather_used_when_key_given(monkeypatch):
    def fake(url, params=None, timeout=None, headers=None):
        assert "openweathermap" in url
        return Resp({"wind": {"speed": 5.0, "gust": 10.0}, "visibility": 3000,
                     "main": {"temp": 18.0}, "rain": {"1h": 2.0}, "clouds": {"all": 75}})

    monkeypatch.setattr(live.requests, "get", fake)
    df, warnings = live.build_live_shipments(baselines(), now=NOW, weather_key="w")
    assert not warnings and set(df["weather_source"]) == {"OpenWeather"}
    row = df.iloc[0]
    assert row["rain_now"] == 2.0 and row["vis_6h"] == 3.0 and row["cloud"] == 75
    assert row["wind_6h"] == pytest.approx(36.0)
