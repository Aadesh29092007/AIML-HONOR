import pandas as pd
import pytest

from lastmile.entities import (BicycleRider, CargoEBikeRider, GeoPoint, Hub, Order, OrderBatch, Rider,
                               RiderFactory, ScooterRider)
from lastmile.exceptions import CapacityExceededError, DataFeedError, InvalidCoordinateError, LastMileError
from lastmile.io_utils import read_feed, write_feed
from lastmile.wrangling import enrich_pings, speed_profile

T0 = pd.Timestamp("2026-11-02 10:00")


def _order(i, kg=1.0, lat=21.14, lon=79.08):
    return Order(f"O{i}", "H", "Nagpur", T0, GeoPoint(lat, lon), 1, kg)


def test_rider_is_abstract():
    with pytest.raises(TypeError):
        Rider("x", "H")  # abstract base cannot be instantiated


def test_factory_builds_registered_kinds():
    assert isinstance(RiderFactory.create("bicycle", "r", "H"), BicycleRider)
    assert isinstance(RiderFactory.create("scooter", "r", "H"), ScooterRider)
    assert isinstance(RiderFactory.create("cargo_ebike", "r", "H"), CargoEBikeRider)
    with pytest.raises(ValueError):
        RiderFactory.create("drone", "r", "H")


def test_capacity_exceeded_count_and_weight():
    b = OrderBatch(RiderFactory.create("bicycle", "R1", "H"), "B1")
    b.add(_order(1)); b.add(_order(2))
    with pytest.raises(CapacityExceededError) as ei:
        b.add(_order(3))
    assert ei.value.capacity == 2 and ei.value.attempted == 3
    assert isinstance(ei.value, LastMileError)
    heavy = OrderBatch(RiderFactory.create("bicycle", "R2", "H"), "B2")
    heavy.add(_order(4, kg=6.0))
    with pytest.raises(CapacityExceededError, match="weight"):
        heavy.add(_order(5, kg=3.0))


def test_dispatch_wave_splits_on_capacity():
    hub = Hub("H", "Nagpur", GeoPoint(21.14, 79.08))
    for i in range(3):
        hub.add_rider(RiderFactory.create("bicycle", f"R{i}", "H"))
    batches = hub.dispatch_wave([_order(i, lat=21.14 + i * 1e-3) for i in range(5)], T0)
    assert [len(b) for b in batches] == [2, 2, 1]
    assert hub.capacity_splits == 2
    assert sum(len(b) for b in batches) == 5


def test_invalid_coordinate():
    with pytest.raises(InvalidCoordinateError):
        GeoPoint(95, 10)


def test_geopoint_distances():
    a, b = GeoPoint(21.1458, 79.0882), GeoPoint(21.1458 + 0.009, 79.0882)
    assert abs(a.haversine_km(b) - 1.0) < 0.01
    assert a.manhattan_km(b) >= a.haversine_km(b) - 1e-9


def test_feed_io_validation(tmp_path, small_world):
    p = write_feed(small_world["traffic"].head(50), tmp_path / "t.csv")
    assert len(read_feed(p, "traffic")) == 50
    with pytest.raises(DataFeedError):
        read_feed(tmp_path / "nope.csv", "traffic")
    bad = tmp_path / "bad.csv"
    small_world["traffic"].drop(columns="congestion").head(5).to_csv(bad, index=False)
    with pytest.raises(DataFeedError, match="missing columns"):
        read_feed(bad, "traffic")


def test_simulation_invariants(small_world):
    d = small_world["deliveries"]
    assert (d.delivered_at > d.created_at).all()
    assert (d.dispatched_at >= d.created_at).all()
    caps = {"bicycle": 2, "scooter": 4, "cargo_ebike": 6}
    assert (d.batch_size <= d.rider_type.map(caps)).all()
    assert d.order_id.is_unique


def test_spatiotemporal_join(small_world):
    w = small_world
    e = enrich_pings(w["pings"].head(20_000), w["traffic"], w["weather"], w["cfg"])
    assert len(e) == 20_000
    assert e.congestion.notna().mean() > 0.99 and e.weather.notna().mean() > 0.99
    prof = speed_profile(e)
    assert set(prof) == {"long", "wide_hour_by_city", "melted", "city_by_weather"}
    assert len(prof["melted"]) == prof["wide_hour_by_city"].size
