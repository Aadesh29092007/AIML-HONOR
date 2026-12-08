"""Discrete-event fleet simulation (Unit I).

``FleetSimulator`` builds Hubs and Riders through the ``RiderFactory``, generates
orders, dispatches them wave by wave (``Hub.dispatch_wave`` relies on
``CapacityExceededError`` to split batches), drives each trip through the
traffic/weather ground truth, and emits two tables:

* ``deliveries`` - one row per order (target: ``duration_min``)
* ``pings``      - raw courier GPS events every ``ping_interval_s`` seconds (~2M rows at full scale)
"""
from __future__ import annotations

import logging
import math

import numpy as np
import pandas as pd

from .config import CITIES, WEATHER_SPEED_FACTOR, SimConfig
from .entities import GeoPoint, Hub, Order, OrderBatch, RiderFactory, EARTH_RADIUS_KM
from .exceptions import InvalidCoordinateError
from .feeds import FeedCube, city_bbox, zone_of

log = logging.getLogger(__name__)

RIDER_MIX = [("bicycle", 0.25), ("scooter", 0.5), ("cargo_ebike", 0.25)]
_HOURLY_DEMAND = np.array([0.1, 0.05, 0.02, 0.02, 0.02, 0.05, 0.2, 0.5, 0.9, 1.0, 0.9, 1.0,
                           1.3, 1.2, 0.9, 0.8, 0.9, 1.1, 1.4, 1.6, 1.7, 1.5, 1.0, 0.4])


def _offset(p: GeoPoint, dx_km: float, dy_km: float) -> GeoPoint:
    lat = p.lat + math.degrees(dy_km / EARTH_RADIUS_KM)
    lon = p.lon + math.degrees(dx_km / (EARTH_RADIUS_KM * math.cos(math.radians(p.lat))))
    return GeoPoint(lat, lon)


class FleetSimulator:
    def __init__(self, cfg: SimConfig, traffic: pd.DataFrame, weather: pd.DataFrame):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.cube = FeedCube(traffic, weather, cfg)
        self.hubs: list[Hub] = self._build_network()
        self._trip_seq = 0
        self._order_seq = 0

    # ------------------------------------------------------------------ setup
    def _build_network(self) -> list[Hub]:
        hubs = []
        kinds, probs = zip(*RIDER_MIX)
        for city, (lat0, lon0) in CITIES.items():
            centre = GeoPoint(lat0, lon0)
            for h in range(self.cfg.hubs_per_city):
                ang = 2 * math.pi * h / self.cfg.hubs_per_city + 0.4
                r = self.cfg.city_radius_km * 0.45
                hub = Hub(f"{city[:3].upper()}-H{h}", city, _offset(centre, r * math.cos(ang), r * math.sin(ang)))
                n = self.cfg.riders_per_hub
                counts = np.round(np.array(probs) * n).astype(int)
                counts[1] += n - counts.sum()
                j = 0
                for kind, cnt in zip(kinds, counts):
                    for _ in range(cnt):
                        hub.add_rider(RiderFactory.create(kind, f"{hub.hub_id}-R{j:02d}", hub.hub_id))
                        j += 1
                hubs.append(hub)
        return hubs

    def _gen_orders(self, hub: Hub, day: pd.Timestamp) -> list[Order]:
        weekend = day.dayofweek >= 5
        n = self.rng.poisson(self.cfg.orders_per_hub_per_day * (1.15 if weekend else 1.0))
        p = _HOURLY_DEMAND / _HOURLY_DEMAND.sum()
        hours = self.rng.choice(24, size=n, p=p)
        secs = np.sort(hours * 3600 + self.rng.uniform(0, 3600, n))
        la0, la1, lo0, lo1 = city_bbox(hub.city, self.cfg.city_radius_km)
        orders = []
        for s in secs:
            r = self.cfg.hub_service_radius_km * math.sqrt(self.rng.uniform(0.02, 1))
            a = self.rng.uniform(0, 2 * math.pi)
            try:
                loc = _offset(hub.location, r * math.cos(a), r * math.sin(a))
                if not (la0 <= loc.lat <= la1 and lo0 <= loc.lon <= lo1):
                    raise InvalidCoordinateError("drop outside city service area")
            except InvalidCoordinateError:
                continue  # skip orders outside the service polygon
            items = int(self.rng.integers(1, 12))
            weight = float(min(7.5, 0.35 * items + self.rng.gamma(2, 0.4)))
            self._order_seq += 1
            orders.append(Order(f"O{self._order_seq:07d}", hub.hub_id, hub.city,
                                day + pd.Timedelta(seconds=float(s)), loc, items, round(weight, 2)))
        return orders

    # ------------------------------------------------------------------ routing
    @staticmethod
    def nearest_neighbour_sequence(hub: Hub, batch: OrderBatch) -> list[int]:
        remaining = list(range(len(batch)))
        stops = list(batch)
        cur, seq = hub.location, []
        while remaining:
            j = min(remaining, key=lambda i: cur.manhattan_km(stops[i].location))
            seq.append(j)
            remaining.remove(j)
            cur = stops[j].location
        return seq

    # ------------------------------------------------------------------ trip
    def _run_trip(self, hub: Hub, batch: OrderBatch, ready: pd.Timestamp, wave_size: int):
        cfg, rng, rider = self.cfg, self.rng, batch.rider
        batch.reorder(self.nearest_neighbour_sequence(hub, batch))
        depart = max(ready, rider.available_at or ready) + pd.Timedelta(minutes=1.5 + 0.5 * len(batch))
        t = depart
        weather = self.cube.weather(hub.city, depart)
        wf = WEATHER_SPEED_FACTOR[weather]
        cur = hub.location
        wp_t, wp_lat, wp_lon, wp_v = [t], [cur.lat], [cur.lon], []
        rows, cum_km = [], 0.0
        stops = list(batch) + [None]          # None = return leg to hub
        for pos, order in enumerate(stops):
            dest = hub.location if order is None else order.location
            km = cur.manhattan_km(dest) * 1.08 + 0.05
            mid_zone = int(zone_of(hub.city, (cur.lat + dest.lat) / 2, (cur.lon + dest.lon) / 2, cfg))
            cong = self.cube.congestion(hub.city, mid_zone, t)
            v = rider.effective_speed_kmph(cong, wf) * rng.lognormal(0, 0.10)
            leg_min = km / v * 60 * rng.lognormal(0, 0.06 + 0.02 * km)   # error grows with distance
            t = t + pd.Timedelta(minutes=leg_min)
            cum_km += km
            wp_t.append(t); wp_lat.append(dest.lat); wp_lon.append(dest.lon); wp_v.append(km / (leg_min / 60))
            if order is None:
                break
            handover = 1.2 + 0.12 * order.n_items + rng.exponential(0.8)
            delivered = t + pd.Timedelta(minutes=handover / 2)
            rows.append({
                "order_id": order.order_id, "hub_id": hub.hub_id, "city": hub.city,
                "rider_id": rider.rider_id, "rider_type": rider.kind, "trip_id": self._trip_seq,
                "batch_id": batch.batch_id, "batch_size": len(batch), "batch_position": pos + 1,
                "created_at": order.created_at, "dispatched_at": depart, "delivered_at": delivered,
                "hub_lat": hub.location.lat, "hub_lon": hub.location.lon,
                "drop_lat": order.location.lat, "drop_lon": order.location.lon,
                "n_items": order.n_items, "weight_kg": order.weight_kg,
                "direct_km": hub.location.haversine_km(order.location),
                "manhattan_km": hub.location.manhattan_km(order.location),
                "route_km": cum_km, "wave_size": wave_size,
            })
            t = t + pd.Timedelta(minutes=handover)
            wp_t.append(t); wp_lat.append(dest.lat); wp_lon.append(dest.lon); wp_v.append(0.0)
            cur = dest
        rider.available_at = t
        rider.trips_completed += 1
        rider.km_travelled += cum_km
        pings = self._trip_pings(rider.rider_id, hub.city, np.array(wp_t, dtype="datetime64[ns]"),
                                 np.array(wp_lat), np.array(wp_lon), np.array(wp_v))
        self._trip_seq += 1
        return rows, pings

    def _trip_pings(self, rider_id, city, wp_t, wp_lat, wp_lon, wp_v):
        """Vectorised GPS emission: piecewise-linear interpolation of the waypoints."""
        t_ns = wp_t.astype(np.int64)
        step = self.cfg.ping_interval_s * 1_000_000_000
        start = t_ns[0] + int(self.rng.integers(0, step))
        pt = np.arange(start, t_ns[-1], step, dtype=np.int64)
        if pt.size == 0:
            return None
        lat = np.interp(pt, t_ns, wp_lat)
        lon = np.interp(pt, t_ns, wp_lon)
        seg = np.clip(np.searchsorted(t_ns, pt, side="right") - 1, 0, len(wp_v) - 1)
        speed = wp_v[seg] * self.rng.lognormal(0, 0.15, pt.size)
        noise = self.cfg.gps_noise_m / 1000 / EARTH_RADIUS_KM
        lat = lat + np.degrees(self.rng.normal(0, noise, pt.size))
        lon = lon + np.degrees(self.rng.normal(0, noise, pt.size))
        # --- realistic GPS faults the SLA audit must detect -------------------------
        jump = self.rng.random(pt.size) < 0.003                      # multipath "teleports" (0.4-1.5 km)
        if jump.any():
            r = self.rng.uniform(0.4, 1.5, jump.sum()) / EARTH_RADIUS_KM
            a = self.rng.uniform(0, 2 * np.pi, jump.sum())
            lat[jump] += np.degrees(r * np.sin(a))
            lon[jump] += np.degrees(r * np.cos(a) / np.cos(np.radians(lat[jump])))
        keep = self.rng.random(pt.size) > 0.02                       # 2 % random packet loss
        if pt.size > 20 and self.rng.random() < 0.15:                 # tunnel / underpass blackout
            s = int(self.rng.integers(1, pt.size - 12))
            keep[s:s + int(self.rng.integers(4, 11))] = False
        keep[0] = keep[-1] = True
        pt, lat, lon, speed = pt[keep], lat[keep], lon[keep], speed[keep]
        return {"rider_id": np.full(pt.size, rider_id, dtype=object), "trip_id": np.full(pt.size, self._trip_seq),
                "city": np.full(pt.size, city, dtype=object), "ts": pt.view("datetime64[ns]"),
                "lat": lat, "lon": lon, "speed_kmph": speed.astype(np.float32)}

    # ------------------------------------------------------------------ main loop
    def run(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        days = pd.date_range(self.cfg.start, periods=self.cfg.n_days, freq="D")
        all_rows, all_pings = [], []
        wave = pd.Timedelta(minutes=self.cfg.wave_minutes)
        for day in days:
            for hub in self.hubs:
                orders = self._gen_orders(hub, day)
                if not orders:
                    continue
                waves: dict[int, list[Order]] = {}
                for o in orders:                       # orders are time-sorted
                    waves.setdefault(int((o.created_at - day) // wave), []).append(o)
                for w, wave_orders in waves.items():
                    ready = day + (int(w) + 1) * wave
                    for batch in hub.dispatch_wave(wave_orders, ready):
                        rows, pings = self._run_trip(hub, batch, ready, len(wave_orders))
                        all_rows.extend(rows)
                        if pings is not None:
                            all_pings.append(pings)
            log.info("simulated %s: %d deliveries so far", day.date(), len(all_rows))
        deliveries = pd.DataFrame(all_rows)
        deliveries["duration_min"] = (deliveries.delivered_at - deliveries.created_at).dt.total_seconds() / 60
        deliveries["queue_wait_min"] = (deliveries.dispatched_at - deliveries.created_at).dt.total_seconds() / 60
        pings = pd.DataFrame({k: np.concatenate([p[k] for p in all_pings]) for k in all_pings[0]})
        pings = pings.sort_values(["rider_id", "ts"], kind="stable").reset_index(drop=True)
        return deliveries, pings

    def fleet_summary(self) -> pd.DataFrame:
        return pd.DataFrame([{"hub_id": h.hub_id, "city": h.city, "rider_id": r.rider_id, "kind": r.kind,
                              "capacity": r.capacity, "trips": r.trips_completed, "km": round(r.km_travelled, 2)}
                             for h in self.hubs for r in h.riders])
