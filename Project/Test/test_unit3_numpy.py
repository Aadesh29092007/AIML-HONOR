import numpy as np

from lastmile import routing_numba as R
from lastmile import vectorized as V

rng = np.random.default_rng(0)


def test_haversine_known_distance():
    # Nagpur -> Mumbai is ~ 685 km great-circle
    d = V.haversine_matrix(np.array([21.1458, 19.0760]), np.array([79.0882, 72.8777]))
    assert 670 < d[0, 1] < 700 and d[0, 0] == 0


def test_all_distance_implementations_agree():
    lat, lon = 12.97 + rng.normal(0, 0.05, 200), 77.59 + rng.normal(0, 0.05, 200)
    a = V.haversine_matrix(lat, lon)
    assert np.allclose(a, V.haversine_outer(lat, lon))
    assert np.allclose(a, V.haversine_ufunc(lat[:, None], lon[:, None], lat[None], lon[None]))
    assert np.allclose(a, a.T)


def test_batched_broadcasting_matches_loop():
    lat, lon = 19 + rng.normal(0, 0.03, (3, 50)), 72.8 + rng.normal(0, 0.03, (3, 50))
    big = V.manhattan_matrix(lat, lon)
    assert big.shape == (3, 50, 50)
    for k in range(3):
        assert np.allclose(big[k], V.manhattan_matrix(lat[k], lon[k]))
    assert V.cross_haversine(lat[:, :4], lon[:, :4], lat, lon).shape == (3, 4, 50)


def test_strided_windows_are_views():
    a = np.arange(100.0)
    w = V.sliding_windows(a, 7)
    assert w.shape == (94, 7) and np.shares_memory(a, w) and not w.flags.writeable
    assert np.allclose(w.mean(1), np.convolve(a, np.ones(7) / 7, "valid"))


def test_ufunc_methods():
    seg = np.arange(1.0, 11.0)
    assert np.allclose(V.route_lengths_reduceat(seg, np.array([0, 4, 7])), [10, 18, 27])
    assert np.all(np.diff(V.monotone_clock(np.array([1, 3, 2, 5, 4]))) >= 0)
    assert V.pings_per_zone(np.array([0, 2, 2, 2]), 3).tolist() == [1, 0, 3]


def test_two_opt_batched_matches_python_and_improves():
    B, n = 12, 25
    lat, lon = 21.14 + rng.normal(0, 0.02, (B, n)), 79.08 + rng.normal(0, 0.02, (B, n))
    D = np.ascontiguousarray(V.manhattan_matrix(lat, lon))
    nn = R.nearest_neighbour_gu(D)
    opt = R.two_opt_gu(D, nn)
    assert opt.shape == (B, n)
    assert all(R.is_valid_tour(t) for t in opt)
    assert np.all(V.tour_length(D, opt) <= V.tour_length(D, nn) + 1e-9)
    for b in range(3):
        assert np.array_equal(opt[b], R.two_opt_python(D[b], nn[b]))
    assert np.array_equal(opt, R.two_opt_gu_parallel(D, nn))
