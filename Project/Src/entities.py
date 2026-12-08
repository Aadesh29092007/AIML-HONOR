"""Domain model for the dispatch & fleet simulation (Unit I - OOP).

Class hierarchy
---------------
* ``GeoPoint``          - immutable, validated coordinate (dataclass, __post_init__ validation)
* ``Rider`` (ABC)       - abstract vehicle/rider; concrete ``BicycleRider``, ``ScooterRider``,
                          ``CargoEBikeRider`` override the abstract capacity/speed properties
* ``RiderFactory``      - registry-based factory (``@RiderFactory.register``) building riders by kind
* ``Order``             - frozen dataclass for a customer order
* ``OrderBatch``        - container (``__len__``, ``__iter__``, ``__contains__``) enforcing capacity by
                          raising ``CapacityExceededError``
* ``Hub``               - dark store that owns riders and dispatches waves of orders into batches
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, ClassVar, Iterable, Iterator

import pandas as pd

from .exceptions import CapacityExceededError, InvalidCoordinateError, NoRiderAvailableError

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True, slots=True)
class GeoPoint:
    lat: float
    lon: float

    def __post_init__(self):
        if not (-90.0 <= self.lat <= 90.0) or not (-180.0 <= self.lon <= 180.0):
            raise InvalidCoordinateError(f"Invalid coordinate ({self.lat}, {self.lon})")

    def haversine_km(self, other: "GeoPoint") -> float:
        p1, p2 = math.radians(self.lat), math.radians(other.lat)
        dphi, dlam = p2 - p1, math.radians(other.lon - self.lon)
        a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlam / 2) ** 2
        return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))

    def manhattan_km(self, other: "GeoPoint") -> float:
        """L1 'city-block' distance on a local equirectangular projection."""
        phi0 = math.radians((self.lat + other.lat) / 2)
        dy = math.radians(other.lat - self.lat) * EARTH_RADIUS_KM
        dx = math.radians(other.lon - self.lon) * EARTH_RADIUS_KM * math.cos(phi0)
        return abs(dx) + abs(dy)


# --------------------------------------------------------------------------- riders
class Rider(ABC):
    """Abstract courier. Subclasses define vehicle capacity and free-flow speed."""

    kind: ClassVar[str] = "abstract"

    def __init__(self, rider_id: str, hub_id: str):
        self.rider_id = rider_id
        self.hub_id = hub_id
        self.available_at: pd.Timestamp | None = None
        self.trips_completed = 0
        self.km_travelled = 0.0

    @property
    @abstractmethod
    def capacity(self) -> int:
        """Maximum number of orders per trip."""

    @property
    @abstractmethod
    def max_weight_kg(self) -> float:
        """Maximum payload weight per trip."""

    @property
    @abstractmethod
    def base_speed_kmph(self) -> float:
        """Free-flow speed in km/h."""

    def effective_speed_kmph(self, congestion: float, weather_factor: float) -> float:
        """Speed under traffic congestion in [0, 1] and a weather multiplier."""
        return max(4.0, self.base_speed_kmph * (1.0 - 0.6 * congestion) * weather_factor)

    def is_available(self, t: pd.Timestamp) -> bool:
        return self.available_at is None or self.available_at <= t

    def __repr__(self) -> str:
        return f"{type(self).__name__}(id={self.rider_id!r}, hub={self.hub_id!r}, cap={self.capacity})"


class RiderFactory:
    """Registry-based factory: ``RiderFactory.create('scooter', ...)``."""

    _registry: ClassVar[dict[str, type[Rider]]] = {}

    @classmethod
    def register(cls, kind: str) -> Callable[[type[Rider]], type[Rider]]:
        def deco(rider_cls: type[Rider]) -> type[Rider]:
            if not issubclass(rider_cls, Rider):
                raise TypeError(f"{rider_cls} is not a Rider")
            rider_cls.kind = kind
            cls._registry[kind] = rider_cls
            return rider_cls
        return deco

    @classmethod
    def create(cls, kind: str, rider_id: str, hub_id: str) -> Rider:
        try:
            return cls._registry[kind](rider_id, hub_id)
        except KeyError:
            raise ValueError(f"Unknown rider kind {kind!r}; known={sorted(cls._registry)}") from None

    @classmethod
    def kinds(cls) -> list[str]:
        return sorted(cls._registry)


@RiderFactory.register("bicycle")
class BicycleRider(Rider):
    capacity = 2            # type: ignore[assignment]  (class attr satisfies abstract property)
    max_weight_kg = 8.0     # type: ignore[assignment]
    base_speed_kmph = 15.0  # type: ignore[assignment]


@RiderFactory.register("scooter")
class ScooterRider(Rider):
    capacity = 4            # type: ignore[assignment]
    max_weight_kg = 15.0    # type: ignore[assignment]
    base_speed_kmph = 26.0  # type: ignore[assignment]


@RiderFactory.register("cargo_ebike")
class CargoEBikeRider(Rider):
    capacity = 6            # type: ignore[assignment]
    max_weight_kg = 30.0    # type: ignore[assignment]
    base_speed_kmph = 20.0  # type: ignore[assignment]


# --------------------------------------------------------------------------- orders
@dataclass(frozen=True, slots=True)
class Order:
    order_id: str
    hub_id: str
    city: str
    created_at: pd.Timestamp
    location: GeoPoint
    n_items: int
    weight_kg: float


class OrderBatch:
    """Orders carried by one rider on one trip. Enforces count and weight limits."""

    def __init__(self, rider: Rider, batch_id: str):
        self.rider = rider
        self.batch_id = batch_id
        self._orders: list[Order] = []

    @property
    def total_weight(self) -> float:
        return sum(o.weight_kg for o in self._orders)

    @property
    def is_full(self) -> bool:
        return len(self._orders) >= self.rider.capacity

    def add(self, order: Order) -> None:
        new_count = len(self._orders) + 1
        new_weight = self.total_weight + order.weight_kg
        if new_count > self.rider.capacity or new_weight > self.rider.max_weight_kg:
            raise CapacityExceededError(self.rider.rider_id, self.rider.capacity, new_count,
                                        self.rider.max_weight_kg, new_weight)
        self._orders.append(order)

    def reorder(self, order_idx: Iterable[int]) -> None:
        """Apply a stop sequence produced by a routing heuristic."""
        idx = list(order_idx)
        if sorted(idx) != list(range(len(self._orders))):
            raise ValueError("reorder() needs a permutation of current stops")
        self._orders = [self._orders[i] for i in idx]

    def __len__(self) -> int:
        return len(self._orders)

    def __iter__(self) -> Iterator[Order]:
        return iter(self._orders)

    def __contains__(self, order: object) -> bool:
        return order in self._orders

    def __repr__(self) -> str:
        return f"OrderBatch({self.batch_id}, rider={self.rider.rider_id}, n={len(self)}, kg={self.total_weight:.1f})"


@dataclass
class Hub:
    hub_id: str
    city: str
    location: GeoPoint
    riders: list[Rider] = field(default_factory=list)
    _batch_seq: int = 0
    capacity_splits: int = 0      # how many times CapacityExceededError forced a new batch

    def add_rider(self, rider: Rider) -> None:
        if rider.hub_id != self.hub_id:
            raise ValueError(f"{rider} belongs to hub {rider.hub_id}, not {self.hub_id}")
        self.riders.append(rider)

    def next_rider(self, t: pd.Timestamp) -> Rider:
        """Rider who becomes free earliest (free now if possible)."""
        if not self.riders:
            raise NoRiderAvailableError(f"Hub {self.hub_id} has no riders")
        return min(self.riders, key=lambda r: (r.available_at or t, r.trips_completed))

    def dispatch_wave(self, orders: list[Order], t: pd.Timestamp) -> list[OrderBatch]:
        """Greedy batching of a wave of orders.

        Orders are added to the current rider's batch until ``CapacityExceededError``
        signals that the batch is full; the exception is caught and a new batch
        is opened for the next-earliest rider. Orders are pre-sorted by angle
        around the hub so that a batch holds geographically close drops.
        """
        if not orders:
            return []
        hub = self.location
        orders = sorted(orders, key=lambda o: math.atan2(o.location.lat - hub.lat, o.location.lon - hub.lon))
        batches: list[OrderBatch] = []
        busy: set[str] = set()

        def open_batch() -> OrderBatch:
            free = [r for r in self.riders if r.rider_id not in busy]
            pool = free if free else self.riders
            rider = min(pool, key=lambda r: (r.available_at or t, r.trips_completed))
            busy.add(rider.rider_id)
            self._batch_seq += 1
            return OrderBatch(rider, f"{self.hub_id}-B{self._batch_seq:06d}")

        current = open_batch()
        for order in orders:
            try:
                current.add(order)
            except CapacityExceededError:
                self.capacity_splits += 1
                batches.append(current)
                current = open_batch()
                current.add(order)  # a single order always fits (weights are capped upstream)
        batches.append(current)
        return batches
