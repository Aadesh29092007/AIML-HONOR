"""SLA audit transformations on Spark DataFrames."""
from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from .geohash import geohash_col

EARTH_R_KM = 6371.0088


def haversine_km_col(lat1, lon1, lat2, lon2):
    """Native Spark column haversine (no UDF)."""
    p1, p2 = F.radians(lat1), F.radians(lat2)
    dphi = p2 - p1
    dlam = F.radians(lon2) - F.radians(lon1)
    a = F.pow(F.sin(dphi / 2), 2) + F.cos(p1) * F.cos(p2) * F.pow(F.sin(dlam / 2), 2)
    return F.lit(2 * EARTH_R_KM) * F.asin(F.sqrt(a))


def epoch_seconds(c):
    """Seconds since epoch for TIMESTAMP or TIMESTAMP_NTZ columns (NTZ cannot be cast to double)."""
    col = F.col(c) if isinstance(c, str) else c
    return F.unix_micros(col.cast("timestamp")) / F.lit(1e6)


@dataclass(frozen=True)
class AuditConfig:
    sla_minutes: float = 30.0
    max_speed_kmph: float = 80.0      # faster than this between pings = GPS teleport
    max_gap_s: float = 90.0           # ping gaps longer than this = signal loss
    geohash_precision: int = 7


class SLAAuditor:
    """Composable audit steps; every method returns a new DataFrame (lazy, Catalyst-optimised)."""

    def __init__(self, sla_minutes: float = 30.0, **kwargs):
        self.cfg = AuditConfig(sla_minutes=sla_minutes, **kwargs)

    # -------------------------------------------------------------- GPS ping quality
    def add_geohash(self, pings: DataFrame, lat="lat", lon="lon") -> DataFrame:
        p = self.cfg.geohash_precision
        return (pings.withColumn(f"gh{p}", geohash_col(lat, lon, p))
                .withColumn("gh5", F.substring(f"gh{p}", 1, 5)))

    def ping_quality(self, pings: DataFrame) -> DataFrame:
        w = Window.partitionBy("rider_id", "trip_id").orderBy("ts")
        prev_lat, prev_lon, prev_ts = F.lag("lat").over(w), F.lag("lon").over(w), F.lag("ts").over(w)
        gap = epoch_seconds("ts") - epoch_seconds(prev_ts)
        return (pings
                .withColumn("gap_s", gap)
                .withColumn("step_km", haversine_km_col(prev_lat, prev_lon, F.col("lat"), F.col("lon")))
                .withColumn("implied_kmph", F.when(F.col("gap_s") > 0, F.col("step_km") / F.col("gap_s") * 3600))
                .withColumn("flag_gap", F.col("gap_s") > self.cfg.max_gap_s)
                .withColumn("flag_teleport", F.col("implied_kmph") > self.cfg.max_speed_kmph))

    def ping_quality_summary(self, q: DataFrame, by=("city",)) -> DataFrame:
        return (q.groupBy(*by)
                .agg(F.count("*").alias("pings"),
                     F.round(F.avg(F.col("flag_gap").cast("int")), 5).alias("gap_rate"),
                     F.round(F.avg(F.col("flag_teleport").cast("int")), 5).alias("teleport_rate"),
                     F.round(F.percentile_approx("gap_s", 0.5), 2).alias("median_gap_s"),
                     F.round(F.percentile_approx("implied_kmph", 0.95), 2).alias("p95_implied_kmph"))
                .orderBy(*by))

    # -------------------------------------------------------------- order SLA
    def order_sla(self, deliveries: DataFrame) -> DataFrame:
        dur = (epoch_seconds("delivered_at") - epoch_seconds("created_at")) / 60
        p = self.cfg.geohash_precision
        return (deliveries
                .withColumn("duration_min", dur)
                .withColumn("sla_breach", F.col("duration_min") > self.cfg.sla_minutes)
                .withColumn("breach_minutes", F.greatest(F.col("duration_min") - self.cfg.sla_minutes, F.lit(0.0)))
                .withColumn("hour", F.hour("created_at"))
                .withColumn(f"drop_gh{p}", geohash_col("drop_lat", "drop_lon", p))
                .withColumn("drop_gh5", F.substring(f"drop_gh{p}", 1, 5)))

    def breach_summary(self, sla: DataFrame, by=("city", "hour")) -> DataFrame:
        return (sla.groupBy(*by)
                .agg(F.count("*").alias("orders"),
                     F.round(F.avg(F.col("sla_breach").cast("int")), 4).alias("breach_rate"),
                     F.round(F.avg("duration_min"), 2).alias("mean_min"),
                     F.round(F.percentile_approx("duration_min", 0.9), 2).alias("p90_min"),
                     F.round(F.sum("breach_minutes"), 1).alias("total_breach_min"))
                .orderBy(*by))

    def rider_scorecard(self, sla: DataFrame, min_orders: int = 20) -> DataFrame:
        w = Window.partitionBy("city").orderBy(F.desc("breach_rate"))
        return (sla.groupBy("city", "rider_id", "rider_type")
                .agg(F.count("*").alias("orders"),
                     F.avg(F.col("sla_breach").cast("int")).alias("breach_rate"),
                     F.avg("duration_min").alias("mean_min"))
                .where(F.col("orders") >= min_orders)
                .withColumn("rank_in_city", F.dense_rank().over(w))
                .withColumn("breach_rate", F.round("breach_rate", 4))
                .withColumn("mean_min", F.round("mean_min", 2)))
