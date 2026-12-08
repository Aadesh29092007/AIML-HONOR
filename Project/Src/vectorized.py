"""Unit III - advanced NumPy: broadcasting, ufunc.outer, strides, ufunc methods, Numba @vectorize.

Distance matrices
-----------------
* ``haversine_matrix``   - multi-axis broadcasting; works on (n,) or batched (..., n) inputs and
                           returns (..., n, n). Batching over cities gives a (C, n, n) tensor.
* ``haversine_outer``    - the same 1-D matrix written only with ufunc.outer
                           (np.subtract.outer / np.multiply.outer).
* ``manhattan_matrix``   - L1 city-block metric on a local projection via np.subtract.outer.
* ``cross_haversine``    - rectangular hubs x drops matrix (H, N) or batched (C, H, N).
"""
from __future__ import annotations

import numpy as np
from numba import vectorize
from numpy.lib.stride_tricks import as_strided, sliding_window_view

R_KM = 6371.0088


# ----------------------------------------------------------------------------- distances
def haversine_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    phi, lam = np.radians(lat), np.radians(lon)
    dphi = phi[..., :, None] - phi[..., None, :]          # (..., n, 1) - (..., 1, n) -> (..., n, n)
    dlam = lam[..., :, None] - lam[..., None, :]
    cphi = np.cos(phi)
    a = np.sin(dphi * 0.5) ** 2 + cphi[..., :, None] * cphi[..., None, :] * np.sin(dlam * 0.5) ** 2
    return 2.0 * R_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def haversine_outer(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    phi, lam = np.radians(lat), np.radians(lon)
    dphi = np.subtract.outer(phi, phi)
    dlam = np.subtract.outer(lam, lam)
    cc = np.multiply.outer(np.cos(phi), np.cos(phi))
    a = np.sin(dphi / 2) ** 2 + cc * np.sin(dlam / 2) ** 2
    return 2.0 * R_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def project_km(lat: np.ndarray, lon: np.ndarray, lat0: float | np.ndarray | None = None):
    """Local equirectangular projection to kilometres (x east, y north)."""
    if lat0 is None:
        lat0 = np.mean(lat, axis=-1, keepdims=True)
    x = np.radians(lon) * R_KM * np.cos(np.radians(lat0))
    y = np.radians(lat) * R_KM
    return x, y


def manhattan_matrix(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """1-D input -> (n, n) with ufunc.outer; batched (..., n) -> (..., n, n) via broadcasting."""
    x, y = project_km(lat, lon)
    if np.ndim(lat) == 1:
        return np.abs(np.subtract.outer(x, x)) + np.abs(np.subtract.outer(y, y))
    return np.abs(x[..., :, None] - x[..., None, :]) + np.abs(y[..., :, None] - y[..., None, :])


def cross_haversine(lat_a, lon_a, lat_b, lon_b) -> np.ndarray:
    """(…, A) x (…, B) -> (…, A, B), e.g. hubs x orders for every city at once."""
    pa, la, pb, lb = map(np.radians, (lat_a, lon_a, lat_b, lon_b))
    a = (np.sin((pa[..., :, None] - pb[..., None, :]) / 2) ** 2
         + np.cos(pa)[..., :, None] * np.cos(pb)[..., None, :] * np.sin((la[..., :, None] - lb[..., None, :]) / 2) ** 2)
    return 2.0 * R_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


@vectorize(["float64(float64, float64, float64, float64)"], nopython=True, cache=True)
def haversine_ufunc(lat1, lon1, lat2, lon2):
    """Numba-compiled scalar kernel promoted to a true NumPy ufunc (broadcasts like one)."""
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dphi = p2 - p1
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlam / 2) ** 2
    return 2.0 * 6371.0088 * np.arcsin(np.sqrt(a))


# ----------------------------------------------------------------------------- strides
def sliding_windows(a: np.ndarray, w: int) -> np.ndarray:
    """Zero-copy (n-w+1, w) view of a 1-D array built directly from strides."""
    a = np.ascontiguousarray(a)
    n = a.shape[0]
    if w > n:
        raise ValueError("window longer than array")
    view = as_strided(a, shape=(n - w + 1, w), strides=(a.strides[0], a.strides[0]), writeable=False)
    return view


def rolling_speed(speed: np.ndarray, w: int = 5) -> np.ndarray:
    """Smoothed GPS speed: mean over a strided window (no data copied for the windows)."""
    return sliding_windows(speed, w).mean(axis=1)


def stride_report(n: int = 2000) -> dict:
    """Demonstrate C vs F order, transposes as views and the cost of non-contiguous access."""
    import time
    c = np.random.default_rng(0).random((n, n))
    f = np.asfortranarray(c)
    t = c.T
    rep = {
        "C_order_strides": c.strides, "F_order_strides": f.strides, "transpose_strides": t.strides,
        "transpose_is_view": bool(np.shares_memory(c, t)), "transpose_is_F_contiguous": bool(t.flags.f_contiguous),
        "column_slice_contiguous_C": bool(c[:, 0].flags.c_contiguous),
        "column_slice_contiguous_F": bool(f[:, 0].flags.c_contiguous),
    }
    t0 = time.perf_counter(); c.sum(axis=1); rep["C_row_sum_ms"] = (time.perf_counter() - t0) * 1e3
    t0 = time.perf_counter(); f.sum(axis=1); rep["F_row_sum_ms"] = (time.perf_counter() - t0) * 1e3
    # zero-copy windows vs a materialised copy
    s = np.arange(1_000_000, dtype=np.float64)
    win = sliding_windows(s, 16)
    rep["window_view_shape"] = win.shape
    rep["window_view_bytes_owned"] = 0 if win.base is not None else win.nbytes
    rep["window_materialised_MB"] = round(win.shape[0] * 16 * 8 / 1e6, 1)
    rep["window_matches_numpy"] = bool(np.array_equal(win, sliding_window_view(s, 16)))
    return rep


# ----------------------------------------------------------------------------- ufunc methods
def route_lengths_reduceat(seg_km: np.ndarray, route_starts: np.ndarray) -> np.ndarray:
    """Total length of many concatenated routes with one ``np.add.reduceat`` call."""
    return np.add.reduceat(seg_km, route_starts)


def cumulative_eta(seg_min: np.ndarray, dwell_min: np.ndarray) -> np.ndarray:
    """Arrival time at each stop: ``np.add.accumulate`` of travel + dwell."""
    return np.add.accumulate(seg_min + np.concatenate([[0.0], dwell_min[:-1]]))


def monotone_clock(ts: np.ndarray) -> np.ndarray:
    """Repair out-of-order GPS clocks with ``np.maximum.accumulate``."""
    return np.maximum.accumulate(ts)


def pings_per_zone(zone_ids: np.ndarray, n_zones: int) -> np.ndarray:
    """Unbuffered histogram with ``np.add.at`` (handles repeated indices correctly)."""
    out = np.zeros(n_zones, dtype=np.int64)
    np.add.at(out, zone_ids, 1)
    return out


def tour_length(D: np.ndarray, tours: np.ndarray) -> np.ndarray:
    """Closed-tour lengths for a batch: fancy indexing D[b, t_i, t_{i+1}] then reduce."""
    nxt = np.roll(tours, -1, axis=-1)
    b = np.arange(tours.shape[0])[:, None]
    return D[b, tours, nxt].sum(axis=-1)
