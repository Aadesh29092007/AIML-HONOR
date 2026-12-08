"""File I/O helpers with validation and custom exceptions (Unit I)."""
from __future__ import annotations

import contextlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterator

import pandas as pd

from .exceptions import DataFeedError

FEED_SCHEMAS: dict[str, set[str]] = {
    "traffic": {"city", "zone", "ts", "congestion"},
    "weather": {"city", "ts", "weather", "temp_c", "precip_mm"},
    "pings": {"rider_id", "trip_id", "city", "ts", "lat", "lon", "speed_kmph"},
    "deliveries": {"order_id", "city", "created_at", "dispatched_at", "delivered_at", "duration_min"},
}


@contextlib.contextmanager
def atomic_write(path: Path, mode: str = "w") -> Iterator:
    """Write to a temp file and rename on success, so readers never see half-written files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, mode) as fh:
            yield fh
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)
        raise


def write_feed(df: pd.DataFrame, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".parquet":
        tmp = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False, coerce_timestamps="us", allow_truncated_timestamps=True)
        os.replace(tmp, path)
    else:
        with atomic_write(path, "w") as fh:
            df.to_csv(fh, index=False)
    return path


def read_feed(path: Path, kind: str, parse_dates: tuple[str, ...] = ("ts",)) -> pd.DataFrame:
    """Read a feed and validate its schema, raising ``DataFeedError`` on any problem."""
    path = Path(path)
    if not path.exists():
        raise DataFeedError(f"{kind} feed not found: {path}")
    try:
        if path.suffix == ".parquet":
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path, parse_dates=[c for c in parse_dates])
    except (ValueError, OSError, pd.errors.ParserError) as exc:
        raise DataFeedError(f"cannot parse {kind} feed {path}: {exc}") from exc
    missing = FEED_SCHEMAS.get(kind, set()) - set(df.columns)
    if missing:
        raise DataFeedError(f"{kind} feed {path.name} missing columns {sorted(missing)}")
    if df.empty:
        raise DataFeedError(f"{kind} feed {path.name} is empty")
    return df


def save_json(obj, path: Path) -> None:
    with atomic_write(Path(path)) as fh:
        json.dump(obj, fh, indent=2, default=str)


def load_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except FileNotFoundError:
        return {}
    except json.JSONDecodeError as exc:
        raise DataFeedError(f"corrupt JSON {path}: {exc}") from exc
