"""Pandas spatial-temporal joins, reshaping and GroupBy method chains (Unit I).

* ``enrich_pings``      - spatial key (zone from lat/lon) + temporal ``merge_asof`` against the
                          15-min traffic feed (by city+zone) and hourly weather feed (by city)
* ``build_model_frame`` - the same as-of joins at dispatch time for every delivery, plus the
                          relational join with the hub table and calendar features
* ``speed_profile``     - GroupBy + pivot_table / melt / stack reshapes, written as method chains
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CITIES, SimConfig
from .feeds import zone_of

PEAK_BINS = [-1, 7, 11, 16, 22, 24]
PEAK_LABELS = ["night", "morning_peak", "midday", "evening_peak", "late"]


def to_ns(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce every datetime column to ns resolution (merge_asof needs identical dtypes)."""
    cols = df.select_dtypes(include=["datetime64"]).columns
    return df.astype({c: "datetime64[ns]" for c in cols}) if len(cols) else df


def add_zone(df: pd.DataFrame, cfg: SimConfig, lat="lat", lon="lon", out="zone") -> pd.DataFrame:
    """Spatial key: vectorised zone id per city (spatial half of the spatio-temporal join)."""
    zones = np.empty(len(df), dtype=np.int64)
    for city in CITIES:
        m = (df["city"] == city).to_numpy()
        if m.any():
            zones[m] = zone_of(city, df.loc[m, lat].to_numpy(), df.loc[m, lon].to_numpy(), cfg)
    return df.assign(**{out: zones})


def enrich_pings(pings: pd.DataFrame, traffic: pd.DataFrame, weather: pd.DataFrame,
                 cfg: SimConfig) -> pd.DataFrame:
    """Attach the latest traffic reading of the ping's zone and the city's current weather."""
    traffic, weather = to_ns(traffic), to_ns(weather)
    out = (pings
           .pipe(to_ns)
           .pipe(add_zone, cfg)
           .sort_values("ts", kind="stable"))
    out = pd.merge_asof(out, traffic.sort_values("ts"), on="ts", by=["city", "zone"],
                        direction="backward", tolerance=pd.Timedelta("15min"))
    out = pd.merge_asof(out, weather.sort_values("ts"), on="ts", by="city",
                        direction="backward", tolerance=pd.Timedelta("1h"))
    return out.sort_values(["rider_id", "ts"], kind="stable").reset_index(drop=True)


def build_model_frame(deliveries: pd.DataFrame, traffic: pd.DataFrame, weather: pd.DataFrame,
                      hubs: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    """Delivery-level modelling table (one row per order)."""
    traffic, weather = to_ns(traffic), to_ns(weather)
    d = (deliveries
         .pipe(to_ns)
         .merge(hubs[["hub_id", "n_riders"]], on="hub_id", how="left", validate="many_to_one")
         .pipe(add_zone, cfg, lat="drop_lat", lon="drop_lon", out="zone")
         .sort_values("dispatched_at"))
    d = pd.merge_asof(d, traffic.rename(columns={"ts": "traffic_ts"}).sort_values("traffic_ts"),
                      left_on="dispatched_at", right_on="traffic_ts", by=["city", "zone"],
                      direction="backward", tolerance=pd.Timedelta("15min"))
    d = pd.merge_asof(d, weather.rename(columns={"ts": "weather_ts"}).sort_values("weather_ts"),
                      left_on="dispatched_at", right_on="weather_ts", by="city",
                      direction="backward", tolerance=pd.Timedelta("1h"))
    hour = d.dispatched_at.dt.hour
    return (d
            .assign(hour=hour,
                    dow=d.dispatched_at.dt.dayofweek,
                    is_weekend=lambda x: (x.dow >= 5).astype(int),
                    peak_period=pd.cut(hour, PEAK_BINS, labels=PEAK_LABELS).astype(str),
                    is_peak=lambda x: x.peak_period.isin(["morning_peak", "evening_peak"]).astype(int),
                    date=d.dispatched_at.dt.normalize(),
                    distance_km=d.route_km.clip(upper=29.9).round(4))
            .drop(columns=["traffic_ts", "weather_ts"])
            .dropna(subset=["congestion", "weather"])   # trips that outlive the feed horizon
            .sort_values("created_at")
            .reset_index(drop=True))


def speed_profile(pings_enriched: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """GroupBy method chains + reshapes on the enriched GPS stream."""
    moving = pings_enriched.query("speed_kmph > 1")
    long = (moving
            .assign(hour=lambda x: x.ts.dt.hour)
            .groupby(["city", "hour", "weather"], observed=True)
            .agg(median_speed=("speed_kmph", "median"),
                 p90_speed=("speed_kmph", lambda s: s.quantile(0.9)),
                 mean_congestion=("congestion", "mean"),
                 n_pings=("speed_kmph", "size"))
            .reset_index())
    wide = (long
            .pivot_table(index="hour", columns="city", values="median_speed", aggfunc="mean")
            .round(2))
    melted = (wide.reset_index()
              .melt(id_vars="hour", var_name="city", value_name="median_speed"))
    weather_x_city = (moving
                      .groupby(["city", "weather"], observed=True)["speed_kmph"].median()
                      .unstack("weather")
                      .round(2))
    return {"long": long, "wide_hour_by_city": wide, "melted": melted, "city_by_weather": weather_x_city}


def rider_kpis(deliveries: pd.DataFrame, sla_minutes: float) -> pd.DataFrame:
    return (deliveries
            .assign(breach=lambda x: x.duration_min > sla_minutes)
            .groupby(["city", "rider_type"], observed=True)
            .agg(orders=("order_id", "count"), mean_duration=("duration_min", "mean"),
                 p90_duration=("duration_min", lambda s: s.quantile(0.9)),
                 breach_rate=("breach", "mean"), avg_batch=("batch_size", "mean"))
            .round(3)
            .sort_values("breach_rate", ascending=False)
            .reset_index())
