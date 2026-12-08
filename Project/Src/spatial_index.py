"""Unit IV - spatio-temporal grid index accelerated with ``@njit(parallel=True)``.

Each GPS ping is mapped to a 3-D cell (time bucket, grid row, grid column).
A counting sort produces a CSR index (``cell_start`` offsets + ``order``
permutation) so a box/time-window query only touches the cells it overlaps.
"""
from __future__ import annotations

import numpy as np
from numba import get_num_threads, njit, prange


class GridSpec:
    def __init__(self, lat_min, lat_max, lon_min, lon_max, t_min, t_max, nx=32, ny=32, dt_s=900):
        self.lat_min, self.lon_min = float(lat_min), float(lon_min)
        self.nx, self.ny = int(nx), int(ny)
        self.dlat = (lat_max - lat_min) / ny * (1 + 1e-9)
        self.dlon = (lon_max - lon_min) / nx * (1 + 1e-9)
        self.t0 = int(t_min)
        self.dt = int(dt_s * 1_000_000_000)
        self.nt = int((t_max - t_min) // self.dt) + 1
        self.ncells = self.nt * self.ny * self.nx

    def as_tuple(self):
        return (self.lat_min, self.lon_min, self.dlat, self.dlon, self.nx, self.ny, self.t0, self.dt, self.nt)

    def meta(self) -> dict:
        return {"lat_min": self.lat_min, "lon_min": self.lon_min, "dlat": self.dlat, "dlon": self.dlon,
                "nx": self.nx, "ny": self.ny, "t0": self.t0, "dt_ns": self.dt, "nt": self.nt}


@njit(parallel=True, cache=True)
def compute_cell_ids(lat, lon, ts, lat_min, lon_min, dlat, dlon, nx, ny, t0, dt, nt):
    n = lat.shape[0]
    out = np.empty(n, dtype=np.int64)
    for i in prange(n):
        gx = int((lon[i] - lon_min) / dlon)
        gy = int((lat[i] - lat_min) / dlat)
        gt = (ts[i] - t0) // dt
        gx = min(max(gx, 0), nx - 1)
        gy = min(max(gy, 0), ny - 1)
        gt = min(max(gt, 0), nt - 1)
        out[i] = (gt * ny + gy) * nx + gx
    return out


@njit(parallel=True, cache=True)
def parallel_histogram(cell_ids, ncells, nchunks):
    """Race-free parallel histogram: private per-chunk counts, then a reduction."""
    n = cell_ids.shape[0]
    local = np.zeros((nchunks, ncells), dtype=np.int64)
    size = (n + nchunks - 1) // nchunks
    for c in prange(nchunks):
        lo = c * size
        hi = min(n, lo + size)
        for i in range(lo, hi):
            local[c, cell_ids[i]] += 1
    counts = np.zeros(ncells, dtype=np.int64)
    for j in prange(ncells):
        acc = 0
        for c in range(nchunks):
            acc += local[c, j]
        counts[j] = acc
    return counts


@njit(cache=True)
def build_csr(cell_ids, counts):
    ncells = counts.shape[0]
    cell_start = np.empty(ncells + 1, dtype=np.int64)
    cell_start[0] = 0
    for j in range(ncells):
        cell_start[j + 1] = cell_start[j] + counts[j]
    cursor = cell_start[:-1].copy()
    order = np.empty(cell_ids.shape[0], dtype=np.int64)
    for i in range(cell_ids.shape[0]):
        c = cell_ids[i]
        order[cursor[c]] = i
        cursor[c] += 1
    return cell_start, order


@njit(cache=True)
def query_box(lat, lon, ts, cell_start, order, lat_lo, lat_hi, lon_lo, lon_hi, t_lo, t_hi,
              lat_min, lon_min, dlat, dlon, nx, ny, t0, dt, nt):
    gx0 = min(max(int((lon_lo - lon_min) / dlon), 0), nx - 1)
    gx1 = min(max(int((lon_hi - lon_min) / dlon), 0), nx - 1)
    gy0 = min(max(int((lat_lo - lat_min) / dlat), 0), ny - 1)
    gy1 = min(max(int((lat_hi - lat_min) / dlat), 0), ny - 1)
    gt0 = min(max((t_lo - t0) // dt, 0), nt - 1)
    gt1 = min(max((t_hi - t0) // dt, 0), nt - 1)
    buf = np.empty(1024, dtype=np.int64)
    k = 0
    for gt in range(gt0, gt1 + 1):
        for gy in range(gy0, gy1 + 1):
            base = (gt * ny + gy) * nx
            for gx in range(gx0, gx1 + 1):
                c = base + gx
                for p in range(cell_start[c], cell_start[c + 1]):
                    i = order[p]
                    if (lat_lo <= lat[i] <= lat_hi and lon_lo <= lon[i] <= lon_hi
                            and t_lo <= ts[i] <= t_hi):
                        if k == buf.shape[0]:
                            nb = np.empty(buf.shape[0] * 2, dtype=np.int64)
                            nb[:k] = buf
                            buf = nb
                        buf[k] = i
                        k += 1
    return np.sort(buf[:k])


@njit(parallel=True, cache=True)
def cell_mean_speed(cell_ids, speed, ncells):
    """Mean speed per spatial cell (time collapsed) - used for density/speed heat-maps."""
    counts = np.zeros(ncells, dtype=np.int64)
    sums = np.zeros(ncells, dtype=np.float64)
    for i in range(cell_ids.shape[0]):
        counts[cell_ids[i]] += 1
        sums[cell_ids[i]] += speed[i]
    out = np.full(ncells, np.nan)
    for j in prange(ncells):
        if counts[j] > 0:
            out[j] = sums[j] / counts[j]
    return out


def build_index(arr: np.ndarray, spec: GridSpec):
    cells = compute_cell_ids(arr["lat"], arr["lon"], arr["ts"], *spec.as_tuple())
    counts = parallel_histogram(cells, spec.ncells, max(2, get_num_threads() * 2))
    cell_start, order = build_csr(cells, counts)
    return cells, cell_start, order


def brute_force_query(arr, lat_lo, lat_hi, lon_lo, lon_hi, t_lo, t_hi) -> np.ndarray:
    m = ((arr["lat"] >= lat_lo) & (arr["lat"] <= lat_hi) & (arr["lon"] >= lon_lo) & (arr["lon"] <= lon_hi)
         & (arr["ts"] >= t_lo) & (arr["ts"] <= t_hi))
    return np.flatnonzero(m)
