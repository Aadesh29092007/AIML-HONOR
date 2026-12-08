"""Custom exception hierarchy (Unit I).

All domain errors derive from ``LastMileError`` so callers can catch the whole
family with one ``except`` while still distinguishing specific failures.
"""
from __future__ import annotations


class LastMileError(Exception):
    """Base class for every domain error raised by this project."""


class CapacityExceededError(LastMileError):
    """Raised when an order cannot be added to a rider's batch.

    Carries structured context so the dispatcher can decide what to do
    (open a new batch, pick a bigger vehicle, defer the order...).
    """

    def __init__(self, rider_id: str, capacity: int, attempted: int,
                 max_weight_kg: float | None = None, attempted_weight_kg: float | None = None):
        self.rider_id = rider_id
        self.capacity = capacity
        self.attempted = attempted
        self.max_weight_kg = max_weight_kg
        self.attempted_weight_kg = attempted_weight_kg
        if attempted_weight_kg is not None and max_weight_kg is not None and attempted_weight_kg > max_weight_kg:
            msg = (f"Rider {rider_id}: weight {attempted_weight_kg:.1f} kg exceeds "
                   f"limit {max_weight_kg:.1f} kg")
        else:
            msg = f"Rider {rider_id}: batch of {attempted} orders exceeds capacity {capacity}"
        super().__init__(msg)


class InvalidCoordinateError(LastMileError, ValueError):
    """Latitude/longitude outside the valid WGS-84 range or outside a service area."""


class NoRiderAvailableError(LastMileError):
    """Hub has no rider registered for dispatch."""


class DataFeedError(LastMileError, IOError):
    """An input feed (GPS, traffic, weather) is missing, empty or malformed."""
