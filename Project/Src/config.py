"""Central configuration for the Last-Mile Delivery & ETA project (Assignment 18).

Every stage reads paths, seeds and scale knobs from here so that the whole
pipeline is reproducible end-to-end (CO1-CO4 reproducibility criterion).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "figures"
TABLE_DIR = OUT_DIR / "tables"
MODEL_DIR = OUT_DIR / "models"
WHEEL_DIR = ROOT / "packages" / "sla_audit" / "dist"

for _d in (DATA_DIR, OUT_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# City centres (lat, lon). Quick-commerce dark-store networks in Indian metros.
CITIES: dict[str, tuple[float, float]] = {
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Nagpur": (21.1458, 79.0882),
}
CITY_CODES = {c: i for i, c in enumerate(CITIES)}

WEATHER_STATES = ("clear", "cloudy", "rain", "heavy_rain", "fog")
# Multiplicative effect of weather on rider speed (ground truth of the simulator).
WEATHER_SPEED_FACTOR = {"clear": 1.00, "cloudy": 0.97, "rain": 0.82, "heavy_rain": 0.66, "fog": 0.86}

# Categorical palette (fixed order, colour-blind validated) used by every figure.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


@dataclass
class SimConfig:
    seed: int = 18
    start: str = "2026-11-02"          # a Monday
    n_days: int = 14
    hubs_per_city: int = 3
    riders_per_hub: int = 14
    orders_per_hub_per_day: int = 300
    city_radius_km: float = 7.0
    hub_service_radius_km: float = 3.2  # quick-commerce dark-store radius
    zone_grid: int = 6                  # zone_grid x zone_grid traffic zones per city
    ping_interval_s: int = 20
    wave_minutes: int = 6               # orders are batched in dispatch waves
    sla_minutes: float = 30.0
    gps_noise_m: float = 8.0

    @classmethod
    def quick(cls) -> "SimConfig":
        """Small configuration for unit tests / smoke runs."""
        return cls(n_days=3, orders_per_hub_per_day=90, riders_per_hub=8)

    def to_json(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def from_json(cls, path: Path) -> "SimConfig":
        return cls(**json.loads(Path(path).read_text()))


@dataclass
class RunConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    dl_epochs: int = 18
    dl_batch: int = 512
    spark_partitions: int = 16
    spark_replicate: int = 1   # >1 multiplies GPS events inside Spark (stress test)
    n_route_problems: int = 256
    route_size: int = 40
