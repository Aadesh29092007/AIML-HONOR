import random

import numpy as np
import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")

from sla_audit import SLAAuditor, encode, geohash_col  # noqa: E402


@pytest.fixture(scope="module")
def spark():
    from lastmile.spark_pipeline import make_spark
    s = make_spark("tests", partitions=4)
    yield s
    s.stop()


def test_jvm_geohash_matches_python(spark):
    rng = random.Random(5)
    pts = [(rng.uniform(-80, 80), rng.uniform(-170, 170)) for _ in range(300)]
    rows = spark.createDataFrame(pts, ["lat", "lon"]).withColumn("gh", geohash_col("lat", "lon", 8)).collect()
    assert all(r.gh == encode(r.lat, r.lon, 8) for r in rows)


def test_ping_quality_flags_teleport_and_gap(spark):
    t = pd.Timestamp("2026-11-02 10:00")
    df = pd.DataFrame({"rider_id": "R", "trip_id": 1, "city": "Nagpur",
                       "ts": [t, t + pd.Timedelta("20s"), t + pd.Timedelta("40s"), t + pd.Timedelta("300s")],
                       "lat": [21.14, 21.1401, 21.16, 21.1402], "lon": [79.08] * 4, "speed_kmph": [10.0] * 4})
    q = SLAAuditor(30).ping_quality(spark.createDataFrame(df)).orderBy("ts").toPandas()
    assert bool(q.flag_teleport.iloc[2]) and bool(q.flag_gap.iloc[3])


def test_order_sla(spark):
    t = pd.Timestamp("2026-11-02 10:00")
    df = pd.DataFrame({"order_id": ["a", "b"], "city": "Delhi", "rider_id": "R", "rider_type": "scooter",
                       "created_at": [t, t], "delivered_at": [t + pd.Timedelta("20min"), t + pd.Timedelta("45min")],
                       "drop_lat": [28.6, 28.61], "drop_lon": [77.2, 77.21]})
    sla = SLAAuditor(30).order_sla(spark.createDataFrame(df)).orderBy("order_id").toPandas()
    assert sla.sla_breach.tolist() == [False, True]
    assert np.isclose(sla.breach_minutes.iloc[1], 15.0)


def test_torch_and_keras_nets_have_same_size():
    from lastmile.eta_torch import SpatioTemporalETANet
    card = [5, 4, 6, 6, 13, 145]
    tnet = SpatioTemporalETANet(15, 2, card)
    n_torch = sum(p.numel() for p in tnet.parameters())
    from lastmile.eta_tf import build_keras
    assert build_keras(15, (8, 2), card).count_params() == pytest.approx(n_torch, rel=0.02)
