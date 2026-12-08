"""Synthetic external feeds: zone-level traffic (15 min) and city-level weather (hourly).

The feeds are generated once, written to disk (File I/O) and re-read by every
downstream stage exactly like real third-party feeds would be.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CITIES, WEATHER_STATES, SimConfig
from .entities import EARTH_RADIUS_KM

# City-specific weather regimes: P(stay), plus stationary bias per state.
_WEATHER_BIAS = {
    "Bengaluru": [0.45, 0.30, 0.17, 0.05, 0.03],
    "Mumbai":    [0.30, 0.25, 0.27, 0.15, 0.03],
    "Delhi":     [0.35, 0.20, 0.05, 0.02, 0.38],   # winter smog/fog
    "Nagpur":    [0.60, 0.25, 0.08, 0.02, 0.05],
}


def city_bbox(city: str, radius_km: float) -> tuple[float, float, float, float]:
    """(lat_min, lat_max, lon_min, lon_max) of a square of +/- radius_km."""
    lat0, lon0 = CITIES[city]
    dlat = np.degrees(radius_km / EARTH_RADIUS_KM)
    dlon = np.degrees(radius_km / (EARTH_RADIUS_KM * np.cos(np.radians(lat0))))
    return lat0 - dlat, lat0 + dlat, lon0 - dlon, lon0 + dlon


def zone_of(city: str, lat, lon, cfg: SimConfig) -> np.ndarray:
    """Vectorised zone id (row * grid + col) of points inside a city bbox."""
    la0, la1, lo0, lo1 = city_bbox(city, cfg.city_radius_km)
    g = cfg.zone_grid
    r = np.clip(((np.asarray(lat) - la0) / (la1 - la0) * g).astype(np.int64), 0, g - 1)
    c = np.clip(((np.asarray(lon) - lo0) / (lo1 - lo0) * g).astype(np.int64), 0, g - 1)
    return r * g + c


def _daily_profile(hours: np.ndarray, weekend: np.ndarray) -> np.ndarray:
    """Bimodal congestion profile with office-hour peaks; flatter on weekends."""
    morning = np.exp(-0.5 * ((hours - 9.3) / 1.2) ** 2)
    evening = np.exp(-0.5 * ((hours - 19.0) / 1.6) ** 2)
    midday = 0.35 * np.exp(-0.5 * ((hours - 13.5) / 2.5) ** 2)
    prof = 0.15 + 0.55 * morning + 0.65 * evening + midday
    return np.where(weekend, 0.55 * prof + 0.12, prof)


def make_traffic_feed(cfg: SimConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed + 1)
    ts = pd.date_range(cfg.start, periods=cfg.n_days * 96, freq="15min")
    hours = ts.hour.to_numpy() + ts.minute.to_numpy() / 60
    weekend = ts.dayofweek.to_numpy() >= 5
    prof = _daily_profile(hours, weekend)
    g = cfg.zone_grid
    rr, cc = np.divmod(np.arange(g * g), g)
    centrality = 1.0 - np.hypot(rr - (g - 1) / 2, cc - (g - 1) / 2) / np.hypot((g - 1) / 2, (g - 1) / 2)
    frames = []
    for k, city in enumerate(CITIES):
        city_scale = {"Bengaluru": 1.15, "Mumbai": 1.1, "Delhi": 1.0, "Nagpur": 0.7}[city]
        # AR(1) noise per zone over time (vectorised over zones)
        eps = rng.normal(0, 0.06, size=(len(ts), g * g))
        ar = np.empty_like(eps)
        ar[0] = eps[0]
        for t in range(1, len(ts)):
            ar[t] = 0.85 * ar[t - 1] + eps[t]
        cong = city_scale * prof[:, None] * (0.55 + 0.45 * centrality[None, :]) + ar
        cong = np.clip(cong, 0.02, 0.97)
        frames.append(pd.DataFrame({
            "city": city,
            "zone": np.tile(np.arange(g * g), len(ts)),
            "ts": np.repeat(ts.to_numpy(), g * g),
            "congestion": cong.ravel().round(4),
        }))
    return pd.concat(frames, ignore_index=True)


def make_weather_feed(cfg: SimConfig) -> pd.DataFrame:
    rng = np.random.default_rng(cfg.seed + 2)
    ts = pd.date_range(cfg.start, periods=cfg.n_days * 24, freq="h")
    k = len(WEATHER_STATES)
    rows = []
    for city in CITIES:
        bias = np.array(_WEATHER_BIAS[city])
        trans = 0.80 * np.eye(k) + 0.20 * bias[None, :]       # sticky Markov chain
        trans /= trans.sum(1, keepdims=True)
        s = rng.choice(k, p=bias)
        states = np.empty(len(ts), dtype=np.int64)
        for i in range(len(ts)):
            states[i] = s
            s = rng.choice(k, p=trans[s])
        lat0 = CITIES[city][0]
        temp = 30 - 0.35 * (lat0 - 12) + 4 * np.sin((ts.hour.to_numpy() - 9) / 24 * 2 * np.pi) + rng.normal(0, 1, len(ts))
        precip = np.where(states == 2, rng.gamma(2, 1.5, len(ts)), np.where(states == 3, rng.gamma(4, 3, len(ts)), 0.0))
        rows.append(pd.DataFrame({
            "city": city, "ts": ts, "weather": np.array(WEATHER_STATES)[states],
            "temp_c": temp.round(1), "precip_mm": precip.round(2),
        }))
    return pd.concat(rows, ignore_index=True)


class FeedCube:
    """Dense NumPy lookup tables of the feeds used inside the simulator hot loop."""

    def __init__(self, traffic: pd.DataFrame, weather: pd.DataFrame, cfg: SimConfig):
        self.t0 = pd.Timestamp(cfg.start)
        cities = list(CITIES)
        g2 = cfg.zone_grid ** 2
        n15 = cfg.n_days * 96
        self.cong = np.zeros((len(cities), g2, n15))
        for k, city in enumerate(cities):
            sub = traffic[traffic.city == city].sort_values(["ts", "zone"])
            self.cong[k] = sub.congestion.to_numpy().reshape(n15, g2).T
        self.weather_idx = np.zeros((len(cities), cfg.n_days * 24), dtype=np.int64)
        lut = {w: i for i, w in enumerate(WEATHER_STATES)}
        for k, city in enumerate(cities):
            sub = weather[weather.city == city].sort_values("ts")
            self.weather_idx[k] = sub.weather.map(lut).to_numpy()
        self.city_k = {c: i for i, c in enumerate(cities)}

    def congestion(self, city: str, zone: int, t: pd.Timestamp) -> float:
        i = int((t - self.t0) / pd.Timedelta("15min"))
        i = min(max(i, 0), self.cong.shape[2] - 1)
        return float(self.cong[self.city_k[city], zone, i])

    def weather(self, city: str, t: pd.Timestamp) -> str:
        i = int((t - self.t0) / pd.Timedelta("1h"))
        i = min(max(i, 0), self.weather_idx.shape[1] - 1)
        return WEATHER_STATES[self.weather_idx[self.city_k[city], i]]
