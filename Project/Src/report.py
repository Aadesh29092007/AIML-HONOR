"""Generates REPORT.md (technical documentation with every measured number) from outputs/results.json."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _f(x, nd=2):
    try:
        return f"{float(x):,.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def _table(records, cols, rename=None, nd=3) -> str:
    df = pd.DataFrame(records)[cols]
    if rename:
        df = df.rename(columns=rename)
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    body = "\n".join("| " + " | ".join(_f(v, nd) if isinstance(v, float) else str(v) for v in row) + " |"
                     for row in df.itertuples(index=False))
    return head + body + "\n"


def write_report(r: dict, path: Path) -> None:
    u1, u2, u3, u4, sp, dl, fin = (r.get(k, {}) for k in ("unit1", "unit2", "unit3", "unit4", "unit5_spark", "unit5_dl", "final"))
    L = []
    a = L.append
    a("# Assignment 18 - Last-Mile Delivery Route Optimisation & Courier ETA Prediction System\n")
    a("*Advanced Python for Machine Learning (25CS03HT0301) - Logistics & Quick-Commerce track - 30 marks.*\n")
    a("This report is generated automatically by `python run_pipeline.py` from `outputs/results.json`; "
      "every number below was measured on the run that produced it.\n")

    # ---------------- Unit I
    a("## Unit I - OOP dispatch & fleet simulation, exceptions, File I/O, Pandas joins (6 marks)\n")
    a(f"* Network: **{u1.get('n_hubs')} hubs** in 4 cities, **{u1.get('n_riders')} riders** built by `RiderFactory` "
      f"(abstract `Rider` -> `BicycleRider` / `ScooterRider` / `CargoEBikeRider`).")
    a(f"* Simulated **{u1.get('n_orders', 0):,} orders** in **{u1.get('n_trips', 0):,} trips**, emitting "
      f"**{u1.get('n_gps_pings', 0):,} GPS pings** (every 20 s).")
    a(f"* `CapacityExceededError` forced **{u1.get('capacity_splits', 0):,}** batch splits inside `Hub.dispatch_wave`; "
      f"batch-size distribution: `{u1.get('batch_size_dist')}`.")
    a(f"* Mean order-to-door time {_f(u1.get('mean_duration_min'))} min; 30-min SLA breach rate {_f(100 * u1.get('sla_breach_rate', 0))} %.")
    cov = u1.get("join_coverage", {})
    a(f"* Spatio-temporal `merge_asof` join of all pings with the 15-min zone traffic feed (by city+zone) and hourly weather "
      f"(by city) took {_f(u1.get('join_seconds'))} s; coverage traffic {_f(100 * cov.get('traffic', 0))} %, "
      f"weather {_f(100 * cov.get('weather', 0))} % (misses are trips running past the feed horizon).\n")
    a("Exception handling demonstrated at run time:\n")
    for k, v in u1.get("exception_demos", {}).items():
        a(f"* `{k}` -> *{v}*")
    a("")

    # ---------------- Unit II
    a("## Unit II - Patsy formulas, statsmodels diagnostics, scikit-learn benchmark (6 marks)\n")
    a(f"Temporal split: train {u2.get('n_train', 0):,} orders, test {u2.get('n_test', 0):,} orders (from {u2.get('split_date')}).\n")
    a("Formulas (spline knots learnt on train, replayed on test with `build_design_matrices`):\n")
    for k, v in u2.get("formulas", {}).items():
        a(f"* **{k}**: `{v}`")
    pt = u2.get("patsy_table", {})
    rows = [{"model": k, **v} for k, v in pt.items() if k.startswith("M")]
    if rows:
        a("\n" + _table(rows, ["model", "n_params", "adj_R2", "AIC", "BIC", "test_MAE", "test_RMSE"]))
    f = pt.get("F_test_spline_vs_linear", {})
    a(f"Nested F-test, B-spline vs linear distance: F = {_f(f.get('F'))}, p = {f.get('p', 0):.2e}.\n")
    h = u2.get("heteroskedasticity", {})
    a("**Heteroskedasticity diagnosis (M2 residuals)**\n")
    a(f"* Breusch-Pagan LM = {_f(h.get('breusch_pagan', {}).get('LM'))}, p = {h.get('breusch_pagan', {}).get('p', 0):.2e}")
    a(f"* White LM = {_f(h.get('white', {}).get('LM'))}, p = {h.get('white', {}).get('p', 0):.2e}")
    a(f"* Goldfeld-Quandt (sorted by distance) F = {_f(h.get('goldfeld_quandt_by_distance', {}).get('F'))}, "
      f"p = {h.get('goldfeld_quandt_by_distance', {}).get('p', 0):.2e}")
    a(f"* Remedies: HC3 robust SEs (largest SE inflation: {h.get('hc3_se_inflation_top')}); "
      f"FGLS/WLS (BP LM falls to {_f(h.get('wls_breusch_pagan_LM'))}); log-duration model with Duan smearing "
      f"(BP LM {_f(h.get('log_model_breusch_pagan_LM'))}).")
    for k in ("test_OLS", "test_WLS", "test_logOLS_smearing"):
        m = h.get(k, {})
        a(f"* {k[5:]}: test MAE {_f(m.get('MAE'))} min, RMSE {_f(m.get('RMSE'))}")
    ar = u2.get("arima", {})
    a(f"\nHourly mean-duration series: ADF p = {ar.get('ADF_p', 0):.2e}; SARIMAX(1,0,1)(1,0,0)24 Ljung-Box Q24 = "
      f"{_f(ar.get('ljung_box_Q24'))} (p = {_f(ar.get('ljung_box_p'), 3)}); 24-h forecast MAE {_f(ar.get('forecast_MAE_24h'))} min.\n")
    bm = u2.get("benchmark", [])
    if bm:
        a("Leak-free scikit-learn `Pipeline`s (GroupKFold by day on train, then test):\n")
        a(_table(bm, ["model", "cv_MAE", "test_MAE", "test_RMSE", "test_R2", "test_within_5min", "fit_seconds"]))

    # ---------------- Unit III
    a("## Unit III - Broadcasting, ufunc.outer, strides, ufunc methods, Numba (6 marks)\n")
    a("All-pairs Haversine for n = 1,000 drops (ms):\n")
    for k, v in u3.get("distance_ms_n1000", {}).items():
        a(f"* {k}: {_f(v)} ms")
    a(f"* All implementations agree: **{u3.get('distance_impls_agree')}**; median Manhattan/Haversine ratio "
      f"{_f(u3.get('manhattan_over_haversine_ratio'), 3)} (approx. 4/pi for random bearings).")
    a(f"* Multi-axis broadcasting: all cities at once -> tensor {u3.get('batched_city_matrix_shape')}; hubs x drops -> "
      f"{u3.get('hub_x_drop_tensor_shape')}; batched == per-city: {u3.get('batched_equals_per_city')}.")
    st = u3.get("strides", {})
    a(f"* Strides: C-order {st.get('C_order_strides')}, F-order {st.get('F_order_strides')}, transpose is a view: "
      f"{st.get('transpose_is_view')}; `as_strided` window view {st.get('window_view_shape')} owns 0 bytes "
      f"(a copy would need {st.get('window_materialised_MB')} MB); strided rolling speed == pandas rolling: "
      f"{u3.get('strided_rolling_equals_pandas')}.")
    ro = u3.get("routing", {})
    a(f"* ufunc methods: `np.add.reduceat` tour lengths match fancy-index lengths: {ro.get('reduceat_matches_tour_length')}; "
      f"`np.maximum.accumulate` repairs clock regressions: {u3.get('maximum_accumulate_monotone')}; `np.add.accumulate` "
      f"stop ETAs; `np.add.at` histograms.\n")
    a(f"**Batched 2-opt with `@guvectorize('(n,n),(n)->(n)')`** on {ro.get('B')} problems x {ro.get('n')} stops:\n")
    a(f"* Numba gufunc (cpu) {_f(ro.get('gufunc_cpu_seconds'), 4)} s, target='parallel' {_f(ro.get('gufunc_parallel_seconds'), 4)} s, "
      f"pure Python {_f(ro.get('python_seconds_extrapolated'))} s -> **{_f(ro.get('speedup_cpu_vs_python'), 0)}x speed-up**.")
    a(f"* Identical tours to the Python reference: {ro.get('numba_equals_python')}; parallel == cpu: {ro.get('parallel_equals_cpu')}; "
      f"all tours valid permutations: {ro.get('valid_tours')}.")
    a(f"* Mean tour length: random {_f(ro.get('mean_km_random'))} km -> nearest-neighbour {_f(ro.get('mean_km_nn'))} km -> "
      f"**2-opt {_f(ro.get('mean_km_2opt'))} km** ({_f(ro.get('mean_saving_vs_nn_pct'))} % saving vs NN).\n")

    # ---------------- Unit IV
    a("## Unit IV - Structured arrays, HDF5, memmap, @njit(parallel=True), visualisation (6 marks)\n")
    a(f"* Structured dtype ({u4.get('itemsize_bytes')} B/record): `{u4.get('dtype')}`; field access is a zero-copy view: "
      f"{u4.get('field_access_is_view')}.")
    hd = u4.get("hdf5", {})
    a(f"* HDF5 `/trajectories/<city>/pings` (chunked, gzip+shuffle): {_f(hd.get('raw_MB'))} MB raw -> {_f(hd.get('file_MB'))} MB on disk, "
      f"written in {_f(hd.get('write_seconds'))} s; city stats computed chunk-by-chunk.")
    mm = u4.get("memmap", {})
    a(f"* `np.memmap` ({_f(mm.get('file_MB'))} MB) block-wise aggregation in {_f(mm.get('blocked_read_seconds'))} s; agrees with HDF5: "
      f"{mm.get('agrees_with_hdf5')}.")
    gi = u4.get("grid_index", {})
    if gi:
        rows = [{"city": k, **v} for k, v in gi.items()]
        a("\nSpatio-temporal grid index (32x32 cells x 15-min buckets, CSR via counting sort, 200 box+time queries per city):\n")
        a(_table(rows, ["city", "n_pings", "cells", "build_ms", "index_query_ms_avg", "brute_force_ms_avg", "speedup", "results_identical"]))
    a("Figures: `outputs/figures/route_maps_2opt.png`, `gps_density_speed_grid.png`, `speed_profile_by_hour.png`, "
      "`eta_error_distributions.png`, `model_benchmark_mae.png`, `dl_training_curves.png`.\n")

    # ---------------- Unit V
    a("## Unit V - PySpark with geohash partitioning, `sla_audit` wheel, PyTorch vs TensorFlow (6 marks)\n")
    a(f"* Spark {sp.get('spark_version')} processed **{sp.get('n_gps_events', 0):,} GPS events**; geohash-7 computed by a native "
      f"JVM expression from the `{sp.get('wheel')}` package (shipped to executors via `addPyFile`).")
    a(f"* `repartition(gh5)` + `partitionBy(city, gh5)` -> {sp.get('n_disk_partitions')} on-disk partitions; shuffle partition rows "
      f"{sp.get('shuffle_partition_rows')}; ingest+partition {_f(sp.get('ingest_partition_seconds'))} s.")
    ca = sp.get("catalyst", {})
    a(f"* Catalyst: `PartitionFilters` present = {ca.get('partition_filters_present')}, `PushedFilters` present = "
      f"{ca.get('pushed_filters_present')}; pruned query {_f(ca.get('pruned_query_seconds'))} s vs full scan "
      f"{_f(ca.get('full_scan_seconds'))} s (plans in `data/spark/catalyst_plan_*.txt`).")
    a(f"* RDD `reduceByKey` counts == DataFrame `groupBy` counts: {sp.get('rdd_vs_dataframe_match')}.")
    if sp.get("sla_by_city"):
        a("\nSLA audit (30-min promise) by city:\n")
        a(_table(sp["sla_by_city"], ["city", "orders", "breach_rate", "mean_min", "p90_min", "total_breach_min"]))
    if sp.get("ping_quality"):
        a("GPS ping-quality audit (window `lag` over rider/trip):\n")
        a(_table(sp["ping_quality"], ["city", "pings", "gap_rate", "teleport_rate", "median_gap_s", "p95_implied_kmph"]))
    a(f"Spark also produced {sp.get('feature_rows', 0):,} geohash-5 x 15-min speed features consumed by the networks.\n")
    if dl:
        a(f"**Spatio-temporal ETA network** - GRU over the last 2 h ({dl.get('seq_shape')}: zone congestion + Spark geohash speed) "
          f"+ 6 embeddings + {dl.get('n_numeric')} numeric features -> MLP, Huber loss, identical in both frameworks.\n")
        rows = [{"framework": k, **dl[k]} for k in ("pytorch", "tensorflow") if k in dl]
        a(_table(rows, ["framework", "params", "epochs_run", "train_seconds", "best_val_mae", "test_MAE", "test_RMSE", "test_R2"]))
        a(f"Correlation between PyTorch and TensorFlow test predictions: {_f(dl.get('frameworks_prediction_corr'), 4)}.\n")

    if fin:
        a("## Final leaderboard (all models, same temporal hold-out)\n")
        a(_table(fin["leaderboard"], ["model", "test_MAE", "test_RMSE", "test_R2", "test_within_5min"]))
        a(f"Best model: **{fin.get('best_model')}**.\n")
    a("## Rubric coverage\n")
    a("See `README.md` -> *Rubric mapping* for the file-by-file map of every requirement.\n")
    Path(path).write_text("\n".join(L))
