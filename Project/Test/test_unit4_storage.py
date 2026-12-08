import h5py
import numpy as np

from lastmile import spatial_index as SI
from lastmile import storage as S


def test_structured_roundtrip_hdf5_memmap(tmp_path, small_world):
    pings = small_world["pings"]
    arr, riders = S.to_structured(pings)
    assert arr.dtype == S.GPS_DTYPE and len(arr) == len(pings)
    h5 = tmp_path / "g.h5"
    S.write_hdf5(h5, arr, riders)
    with h5py.File(h5, "r") as f:
        ds = f["trajectories/Mumbai/pings"]
        assert ds.compression == "gzip" and ds.chunks is not None
        assert f["trajectories/Mumbai"].attrs["n_pings"] == (arr["city_code"] == 1).sum()
    total = sum(len(S.read_city(h5, c, ["lat"])) for c in ("Bengaluru", "Mumbai", "Delhi", "Nagpur"))
    assert total == len(arr)
    S.write_memmap(tmp_path / "g.dat", arr)
    mm = S.memmap_city_speed(tmp_path / "g.dat", len(arr))
    st = S.chunked_city_stats(h5).set_index("city")
    assert np.allclose(mm.set_index("city").loc[st.index, "mean_speed"], st.mean_speed, rtol=1e-5)


def test_grid_index_equals_brute_force(small_world):
    arr, _ = S.to_structured(small_world["pings"])
    a = arr[arr["city_code"] == 0]
    spec = SI.GridSpec(a["lat"].min(), a["lat"].max(), a["lon"].min(), a["lon"].max(), a["ts"].min(), a["ts"].max(),
                       nx=16, ny=16)
    cells, cs, order = SI.build_index(a, spec)
    assert cs[-1] == len(a) and np.array_equal(np.sort(order), np.arange(len(a)))
    assert np.array_equal(SI.parallel_histogram(cells, spec.ncells, 4), np.bincount(cells, minlength=spec.ncells))
    rng = np.random.default_rng(3)
    for _ in range(25):
        i = rng.integers(len(a))
        q = (a["lat"][i] - .01, a["lat"][i] + .01, a["lon"][i] - .01, a["lon"][i] + .01,
             a["ts"][i] - 3600 * 10 ** 9, a["ts"][i] + 3600 * 10 ** 9)
        got = SI.query_box(a["lat"], a["lon"], a["ts"], cs, order, *q, *spec.as_tuple())
        assert np.array_equal(got, SI.brute_force_query(a, *q))
