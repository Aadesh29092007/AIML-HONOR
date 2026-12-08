"""Unit V - PySpark processing of millions of courier GPS events.

1. Ingest raw GPS parquet (optionally replicated for stress testing).
2. Geohash every event with the packaged ``sla_audit`` JVM expression and
   *geohash-partition*: ``repartition(N, gh5)`` + ``partitionBy(city, gh5)`` on disk.
3. Inspect Catalyst plans (parsed/analysed/optimised/physical) and prove partition pruning.
4. RDD ``reduceByKey`` cross-check against the DataFrame aggregation.
5. Run the SLA audit (ping quality, order SLA breaches, rider scorecards).
6. Emit 15-minute geohash speed features that feed the deep-learning ETA model.
"""
from __future__ import annotations

import contextlib
import io
import logging
import os
import shutil
import sys
import time
from operator import add
from pathlib import Path

log = logging.getLogger(__name__)


def make_spark(app: str = "lastmile-eta", partitions: int = 16):
    from pyspark.sql import SparkSession
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = (SparkSession.builder.master("local[*]").appName(app)
             .config("spark.driver.memory", "3g")
             .config("spark.sql.shuffle.partitions", str(partitions))
             .config("spark.sql.adaptive.enabled", "true")
             .config("spark.sql.execution.arrow.pyspark.enabled", "true")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def ship_wheel(spark, wheel: Path) -> str:
    """Distribute the sla_audit wheel to executors (a wheel is a zip -> zipimport-able)."""
    zpath = Path("/tmp") / (wheel.stem + ".zip")
    shutil.copy(wheel, zpath)
    spark.sparkContext.addPyFile(str(zpath))
    return str(zpath)


def _explain(df, mode: str = "formatted") -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode=mode)
    return buf.getvalue()


def run_spark_stage(pings_path: Path, deliveries_path: Path, out_dir: Path, wheel: Path,
                    sla_minutes: float, partitions: int = 16, replicate: int = 1) -> dict:
    from pyspark.sql import functions as F

    import sla_audit
    from sla_audit import SLAAuditor

    spark = make_spark(partitions=partitions)
    res: dict = {"spark_version": spark.version, "sla_audit_version": sla_audit.__version__,
                 "wheel": wheel.name, "shipped_as": ship_wheel(spark, wheel)}
    auditor = SLAAuditor(sla_minutes=sla_minutes, geohash_precision=7)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 1. ingest
    t0 = time.perf_counter()
    pings = spark.read.parquet(str(pings_path))
    if replicate > 1:
        reps = spark.range(replicate).withColumnRenamed("id", "rep")
        pings = (pings.crossJoin(reps)
                 .withColumn("lat", F.col("lat") + F.col("rep") * F.lit(2e-5))
                 .withColumn("rider_id", F.concat_ws("#", "rider_id", F.col("rep").cast("string")))
                 .drop("rep"))
    # ---------------------------------------------------------------- 2. geohash partitioning
    geo = auditor.add_geohash(pings).repartition(partitions, "gh5")
    part_sizes = (geo.groupBy(F.spark_partition_id().alias("pid")).count().toPandas())
    part_dir = out_dir / "pings_by_geohash"
    (geo.write.mode("overwrite").partitionBy("city", "gh5").parquet(str(part_dir)))
    n_events = spark.read.parquet(str(part_dir)).count()
    res["ingest_partition_seconds"] = time.perf_counter() - t0
    res["n_gps_events"] = int(n_events)
    res["n_disk_partitions"] = sum(1 for p in part_dir.glob("city=*/gh5=*"))
    res["shuffle_partition_rows"] = {"min": int(part_sizes["count"].min()), "max": int(part_sizes["count"].max()),
                                     "mean": float(part_sizes["count"].mean())}

    # ---------------------------------------------------------------- 3. Catalyst inspection
    stored = spark.read.parquet(str(part_dir))
    top = (stored.where(F.col("city") == "Mumbai").groupBy("gh5").count()
           .orderBy(F.desc("count")).first()["gh5"])
    pruned = (stored.where((F.col("city") == "Mumbai") & (F.col("gh5") == top) & (F.col("speed_kmph") > 1))
              .groupBy(F.window("ts", "15 minutes")).agg(F.avg("speed_kmph").alias("avg_speed")))
    plan_fmt = _explain(pruned, "formatted")
    plan_ext = _explain(pruned, "extended")
    (out_dir / "catalyst_plan_formatted.txt").write_text(plan_fmt)
    (out_dir / "catalyst_plan_extended.txt").write_text(plan_ext)
    t0 = time.perf_counter(); n_pruned = pruned.count(); t_pruned = time.perf_counter() - t0
    full_scan = (stored.where(F.col("speed_kmph") > 1).groupBy(F.window("ts", "15 minutes")).agg(F.avg("speed_kmph")))
    t0 = time.perf_counter(); full_scan.count(); t_full = time.perf_counter() - t0
    res["catalyst"] = {"query_gh5": top, "partition_filters_present": "PartitionFilters" in plan_fmt,
                       "pushed_filters_present": "PushedFilters" in plan_fmt,
                       "pruned_query_seconds": t_pruned, "full_scan_seconds": t_full, "pruned_windows": int(n_pruned)}

    # ---------------------------------------------------------------- 4. RDD cross-check
    city_df = stored.where(F.col("city") == "Mumbai")
    rdd_counts = dict(city_df.select("gh5").rdd.map(lambda r: (r.gh5, 1)).reduceByKey(add).collect())
    df_counts = {r.gh5: r["count"] for r in city_df.groupBy("gh5").count().collect()}
    res["rdd_vs_dataframe_match"] = rdd_counts == df_counts
    res["mumbai_gh5_cells"] = len(df_counts)

    # ---------------------------------------------------------------- 5. SLA audit
    t0 = time.perf_counter()
    quality = auditor.ping_quality(stored)
    q_summary = auditor.ping_quality_summary(quality, by=("city",)).toPandas()
    deliveries = spark.read.parquet(str(deliveries_path))
    sla = auditor.order_sla(deliveries).cache()
    by_hour = auditor.breach_summary(sla, by=("city", "hour")).toPandas()
    by_cell = (auditor.breach_summary(sla, by=("city", "drop_gh5")).where(F.col("orders") >= 30)
               .orderBy(F.desc("breach_rate")).toPandas())
    by_city = auditor.breach_summary(sla, by=("city",)).toPandas()
    riders = auditor.rider_scorecard(sla).where(F.col("rank_in_city") <= 5).orderBy("city", "rank_in_city").toPandas()
    res["audit_seconds"] = time.perf_counter() - t0
    for name, frame in (("ping_quality_by_city", q_summary), ("sla_breach_by_city_hour", by_hour),
                        ("sla_breach_by_geohash5", by_cell), ("sla_breach_by_city", by_city),
                        ("rider_scorecard_top5", riders)):
        frame.to_csv(out_dir / f"{name}.csv", index=False)
    res["sla_by_city"] = by_city.to_dict(orient="records")
    res["ping_quality"] = q_summary.to_dict(orient="records")

    # ---------------------------------------------------------------- 6. DL features
    t0 = time.perf_counter()
    feats = (stored.where(F.col("speed_kmph") > 1)
             .withColumn("bucket", F.window("ts", "15 minutes").start)
             .groupBy("city", "gh5", "bucket")
             .agg(F.percentile_approx("speed_kmph", 0.5).alias("median_speed"),
                  F.count("*").alias("n_pings"),
                  F.countDistinct("rider_id").alias("n_riders")))
    feats_pd = feats.toPandas()
    feats_pd.to_parquet(out_dir / "geohash5_speed_15min.parquet", index=False)
    res["feature_rows"] = len(feats_pd)
    res["feature_seconds"] = time.perf_counter() - t0
    sla.unpersist()
    spark.stop()
    return res
