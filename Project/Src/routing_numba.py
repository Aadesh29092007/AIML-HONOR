"""Unit III - batched 2-opt local-search routing kernel with Numba ``@guvectorize``.

Layout signature ``(n,n),(n)->(n)``: one distance matrix and one initial tour in,
one improved tour out. Passing stacked inputs ``D[B,n,n]`` and ``tours[B,n]``
makes NumPy's gufunc machinery loop over the batch dimension B in compiled code;
``target='parallel'`` spreads the B problems across CPU cores.

Tours are closed and node 0 (the hub/depot) is pinned at position 0.
"""
from __future__ import annotations

import numpy as np
from numba import guvectorize, njit


def _two_opt_body(D, tour_in, tour_out):
    n = tour_in.shape[0]
    for i in range(n):
        tour_out[i] = tour_in[i]
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                a = tour_out[i - 1]
                b = tour_out[i]
                c = tour_out[k]
                d = tour_out[(k + 1) % n]
                delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
                if delta < -1e-10:
                    lo, hi = i, k
                    while lo < hi:                       # reverse segment in place
                        tmp = tour_out[lo]
                        tour_out[lo] = tour_out[hi]
                        tour_out[hi] = tmp
                        lo += 1
                        hi -= 1
                    improved = True


_SIG = ["void(float64[:,:], int64[:], int64[:])"]
two_opt_gu = guvectorize(_SIG, "(n,n),(n)->(n)", nopython=True, target="cpu", cache=True)(_two_opt_body)
two_opt_gu_parallel = guvectorize(_SIG, "(n,n),(n)->(n)", nopython=True, target="parallel")(_two_opt_body)


@guvectorize(["void(float64[:,:], int64[:])"], "(n,n)->(n)", nopython=True, cache=True)
def nearest_neighbour_gu(D, tour):
    """Batched greedy construction heuristic (initial tours for 2-opt)."""
    n = D.shape[0]
    visited = np.zeros(n, dtype=np.bool_)
    tour[0] = 0
    visited[0] = True
    cur = 0
    for pos in range(1, n):
        best, best_j = 1e300, -1
        for j in range(n):
            if not visited[j] and D[cur, j] < best:
                best, best_j = D[cur, j], j
        tour[pos] = best_j
        visited[best_j] = True
        cur = best_j


def two_opt_python(D: np.ndarray, tour: np.ndarray) -> np.ndarray:
    """Pure-Python reference implementation (same algorithm) for verification/benchmarking."""
    t = [int(x) for x in tour]
    n = len(t)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                a, b, c, d = t[i - 1], t[i], t[k], t[(k + 1) % n]
                if D[a, c] + D[b, d] - D[a, b] - D[c, d] < -1e-10:
                    t[i:k + 1] = t[i:k + 1][::-1]
                    improved = True
    return np.array(t, dtype=np.int64)


@njit(cache=True)
def is_valid_tour(tour) -> bool:
    n = tour.shape[0]
    seen = np.zeros(n, dtype=np.bool_)
    for v in tour:
        if v < 0 or v >= n or seen[v]:
            return False
        seen[v] = True
    return tour[0] == 0
