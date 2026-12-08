"""Unit IV - structured arrays, HDF5 trajectory store and np.memmap out-of-core processing.

HDF5 layout (``data/gps_trajectories.h5``)::

    /                                   attrs: project, created, n_cities, dtype
    /trajectories/<City>/pings          structured dataset (GPS_DTYPE), chunked + gzip + shuffle
    /trajectories/<City>/riders         structured dataset (RIDER_DTYPE) - rider lookup table
    /trajectories/<City>                attrs: bbox, centre, n_pings, t_min, t_max
    /index/<City>/{cell_start, order}   CSR spatio-temporal grid index built by @njit kernels
"""
from __future__ import annotations

import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .config import CITIES, CITY_CODES

GPS_DTYPE = np.dtype([
    ("rider_idx", "<i4"),     # integer key into the riders table
    ("trip_id", "<i4"),
    ("ts", "<i8"),            # epoch nanoseconds
    ("lat", "<f8"),
    ("lon", "<f8"),
    ("speed_kmph", "<f4"),
    ("city_code", "i1"),
])
RIDER_DTYPE = np.dtype([("rider_idx", "<i4"), ("rider_id", "S16"), ("hub_id", "S8")])


def to_structured(pings: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """DataFrame -> (pings structured array, riders structured array)."""
    codes, uniques = pd.factorize(pings["rider_id"], sort=True)
    arr = np.empty(len(pings), dtype=GPS_DTYPE)
    arr["rider_idx"] = codes
    arr["trip_id"] = pings["trip_id"].to_numpy()
    arr["ts"] = pings["ts"].astype("datetime64[ns]").to_numpy().view("i8")
    arr["lat"] = pings["lat"].to_numpy()
    arr["lon"] = pings["lon"].to_numpy()
    arr["speed_kmph"] = pings["speed_kmph"].to_numpy()
    arr["city_code"] = pings["city"].map(CITY_CODES).to_numpy()
    riders = np.empty(len(uniques), dtype=RIDER_DTYPE)
    riders["rider_idx"] = np.arange(len(uniques))
    riders["rider_id"] = np.array(uniques, dtype="S16")
    riders["hub_id"] = np.array([u.rsplit("-", 1)[0] for u in uniques], dtype="S8")
    return arr, riders


def write_hdf5(path: Path, arr: np.ndarray, riders: np.ndarray, chunk: int = 65_536) -> dict:
    t0 = time.perf_counter()
    with h5py.File(path, "w") as f:
        f.attrs.update(project="Assignment 18 last-mile ETA", created=str(pd.Timestamp.now()),
                       n_cities=len(CITIES), dtype=str(GPS_DTYPE.descr))
        for city, code in CITY_CODES.items():
            sub = arr[arr["city_code"] == code]
            sub = sub[np.lexsort((sub["ts"], sub["rider_idx"]))]          # rider-major, time-minor
            g = f.require_group(f"trajectories/{city}")
            g.create_dataset("pings", data=sub, chunks=(min(chunk, max(1, len(sub))),),
                             compression="gzip", compression_opts=4, shuffle=True)
            used = np.unique(sub["rider_idx"])
            g.create_dataset("riders", data=riders[used])
            g.attrs.update(bbox=[sub["lat"].min(), sub["lat"].max(), sub["lon"].min(), sub["lon"].max()],
                           centre=list(CITIES[city]), n_pings=len(sub),
                           t_min=int(sub["ts"].min()), t_max=int(sub["ts"].max()))
    return {"write_seconds": time.perf_counter() - t0, "file_MB": Path(path).stat().st_size / 1e6,
            "raw_MB": arr.nbytes / 1e6}


def read_city(path: Path, city: str, fields: list[str] | None = None) -> np.ndarray:
    with h5py.File(path, "r") as f:
        ds = f[f"trajectories/{city}/pings"]
        return ds.fields(fields)[:] if fields else ds[:]


def chunked_city_stats(path: Path) -> pd.DataFrame:
    """Out-of-core pass over every city dataset chunk by chunk (never loads a full city)."""
    rows = []
    with h5py.File(path, "r") as f:
        for city in f["trajectories"]:
            ds = f[f"trajectories/{city}/pings"]
            step = ds.chunks[0]
            n, s, s2, mv = 0, 0.0, 0.0, 0
            for start in range(0, ds.shape[0], step):
                block = ds.fields("speed_kmph")[start:start + step].astype(np.float64)
                n += block.size; s += block.sum(); s2 += (block ** 2).sum(); mv += (block > 1).sum()
            mean = s / n
            rows.append({"city": city, "n_pings": n, "mean_speed": mean,
                         "std_speed": np.sqrt(s2 / n - mean ** 2), "moving_share": mv / n,
                         "chunks": int(np.ceil(ds.shape[0] / step)),
                         "compression": ds.compression, "chunk_rows": step})
    return pd.DataFrame(rows)


def write_memmap(path: Path, arr: np.ndarray, block: int = 250_000) -> np.memmap:
    mm = np.memmap(path, dtype=GPS_DTYPE, mode="w+", shape=(arr.shape[0],))
    for s in range(0, arr.shape[0], block):          # stream in blocks (as if from a socket)
        mm[s:s + block] = arr[s:s + block]
    mm.flush()
    return mm


def memmap_city_speed(path: Path, n: int, block: int = 200_000) -> pd.DataFrame:
    """Re-open read-only and aggregate in blocks; RAM use is O(block), not O(n)."""
    mm = np.memmap(path, dtype=GPS_DTYPE, mode="r", shape=(n,))
    k = len(CITY_CODES)
    tot, cnt = np.zeros(k), np.zeros(k, dtype=np.int64)
    for s in range(0, n, block):
        b = mm[s:s + block]
        np.add.at(tot, b["city_code"], b["speed_kmph"])
        np.add.at(cnt, b["city_code"], 1)
    return pd.DataFrame({"city": list(CITY_CODES), "n_pings": cnt, "mean_speed": tot / cnt})


def write_index(path: Path, city: str, cell_start: np.ndarray, order: np.ndarray, meta: dict) -> None:
    with h5py.File(path, "a") as f:
        g = f.require_group(f"index/{city}")
        for name, data in (("cell_start", cell_start), ("order", order)):
            if name in g:
                del g[name]
            g.create_dataset(name, data=data, compression="gzip")
        g.attrs.update(meta)
