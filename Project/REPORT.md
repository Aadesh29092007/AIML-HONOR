# Assignment 18 - Last-Mile Delivery Route Optimisation & Courier ETA Prediction System

*Advanced Python for Machine Learning (25CS03HT0301) - Logistics & Quick-Commerce track - 30 marks.*

This report is generated automatically by `python run_pipeline.py` from `outputs/results.json`; every number below was measured on the run that produced it.

## Unit I - OOP dispatch & fleet simulation, exceptions, File I/O, Pandas joins (6 marks)

* Network: **12 hubs** in 4 cities, **168 riders** built by `RiderFactory` (abstract `Rider` -> `BicycleRider` / `ScooterRider` / `CargoEBikeRider`).
* Simulated **52,618 orders** in **27,510 trips**, emitting **3,601,268 GPS pings** (every 20 s).
* `CapacityExceededError` forced **3,481** batch splits inside `Hub.dispatch_wave`; batch-size distribution: `{'1': 11692, '2': 19340, '3': 10620, '4': 8880, '5': 1210, '6': 876}`.
* Mean order-to-door time 29.41 min; 30-min SLA breach rate 36.61 %.
* Spatio-temporal `merge_asof` join of all pings with the 15-min zone traffic feed (by city+zone) and hourly weather (by city) took 4.73 s; coverage traffic 99.95 %, weather 99.95 % (misses are trips running past the feed horizon).

Exception handling demonstrated at run time:

* `CapacityExceededError` -> *Rider DEMO-R0: batch of 3 orders exceeds capacity 2*
* `InvalidCoordinateError` -> *Invalid coordinate (123.0, 79.0)*
* `DataFeedError` -> *traffic feed not found: /home/claude/lastmile_eta/data/raw/missing_feed.csv*
* `FactoryValueError` -> *Unknown rider kind 'drone'; known=['bicycle', 'cargo_ebike', 'scooter']*

## Unit II - Patsy formulas, statsmodels diagnostics, scikit-learn benchmark (6 marks)

Temporal split: train 37,326 orders, test 15,287 orders (from 2026-11-12).

Formulas (spline knots learnt on train, replayed on test with `build_design_matrices`):

* **M0_linear_distance**: `duration_min ~ distance_km + C(peak_period, Treatment('midday')) + C(weather, Treatment('clear')) + C(rider_type, Sum) + C(city, Helmert) + congestion + n_items + batch_position + queue_wait_min`
* **M1_bspline_distance**: `duration_min ~ bs(distance_km, df=5, degree=3, lower_bound=0, upper_bound=30) + C(peak_period, Treatment('midday')) + C(weather, Treatment('clear')) + C(rider_type, Sum) + C(city, Helmert) + congestion + n_items + batch_position + queue_wait_min`
* **M2_spline_peak_interaction**: `duration_min ~ cr(distance_km, df=5, constraints='center', lower_bound=0, upper_bound=30) + is_peak:bs(distance_km, df=3, lower_bound=0, upper_bound=30) + C(peak_period, Treatment('midday')):congestion + C(peak_period, Treatment('midday')) + C(weather, Treatment('clear')) + C(rider_type, Sum) + C(city, Helmert) + congestion + n_items + batch_position + queue_wait_min`

| model | n_params | adj_R2 | AIC | BIC | test_MAE | test_RMSE |
|---|---|---|---|---|---|---|
| M0_linear_distance | 19 | 0.902 | 233,473.920 | 233,635.942 | 3.636 | 5.283 |
| M1_bspline_distance | 23 | 0.903 | 233,126.451 | 233,322.582 | 3.657 | 5.267 |
| M2_spline_peak_interaction | 30 | 0.905 | 232,418.316 | 232,674.139 | 3.644 | 5.242 |

Nested F-test, B-spline vs linear distance: F = 89.24, p = 1.28e-75.

**Heteroskedasticity diagnosis (M2 residuals)**

* Breusch-Pagan LM = 4,256.81, p = 0.00e+00
* White LM = 3,491.23, p = 0.00e+00
* Goldfeld-Quandt (sorted by distance) F = 10.75, p = 0.00e+00
* Remedies: HC3 robust SEs (largest SE inflation: {'is_peak:bs(distance_km, df=3, lower_bound=0, upper_bound=30)[2]': 2.161, "cr(distance_km, df=5, constraints='center', lower_bound=0, upper_bound=30)[4]": 2.021, 'is_peak:bs(distance_km, df=3, lower_bound=0, upper_bound=30)[1]': 1.915, "C(weather, Treatment('clear'))[T.heavy_rain]": 1.486, 'is_peak:bs(distance_km, df=3, lower_bound=0, upper_bound=30)[0]': 1.443, 'batch_position': 1.258}); FGLS/WLS (BP LM falls to 2,620.64); log-duration model with Duan smearing (BP LM 1,634.82).
* OLS: test MAE 3.64 min, RMSE 5.24
* WLS: test MAE 3.40 min, RMSE 5.31
* logOLS_smearing: test MAE 3.01 min, RMSE 4.81

Hourly mean-duration series: ADF p = 3.61e-21; SARIMAX(1,0,1)(1,0,0)24 Ljung-Box Q24 = 56.48 (p = 0.000); 24-h forecast MAE 1.81 min.

Leak-free scikit-learn `Pipeline`s (GroupKFold by day on train, then test):

| model | cv_MAE | test_MAE | test_RMSE | test_R2 | test_within_5min | fit_seconds |
|---|---|---|---|---|---|---|
| HistGradientBoosting | 2.744 | 2.617 | 4.086 | 0.943 | 0.859 | 1.921 |
| RandomForest | 3.015 | 2.857 | 4.492 | 0.931 | 0.839 | 34.070 |
| Patsy-logOLS (M2) | nan | 3.014 | 4.814 | 0.921 | 0.835 | nan |
| Patsy-WLS (M2) | nan | 3.402 | 5.306 | 0.904 | 0.806 | nan |
| LinearRegression | 3.701 | 3.627 | 5.245 | 0.906 | 0.770 | 0.112 |
| Patsy-OLS (M2) | nan | 3.644 | 5.242 | 0.907 | 0.770 | nan |
| Ridge+Spline | 3.712 | 3.647 | 5.237 | 0.907 | 0.767 | 0.129 |
| KNN(k=25) | 4.342 | 4.126 | 6.420 | 0.860 | 0.749 | 0.065 |

## Unit III - Broadcasting, ufunc.outer, strides, ufunc methods, Numba (6 marks)

All-pairs Haversine for n = 1,000 drops (ms):

* broadcast: 19.82 ms
* ufunc.outer: 18.34 ms
* numba @vectorize: 30.31 ms
* python loop (extrapolated to n=1000): 1,772.19 ms
* All implementations agree: **True**; median Manhattan/Haversine ratio 1.274 (approx. 4/pi for random bearings).
* Multi-axis broadcasting: all cities at once -> tensor [4, 400, 400]; hubs x drops -> [4, 3, 400]; batched == per-city: True.
* Strides: C-order [12000, 8], F-order [8, 12000], transpose is a view: True; `as_strided` window view [999985, 16] owns 0 bytes (a copy would need 128.0 MB); strided rolling speed == pandas rolling: True.
* ufunc methods: `np.add.reduceat` tour lengths match fancy-index lengths: True; `np.maximum.accumulate` repairs clock regressions: True; `np.add.accumulate` stop ETAs; `np.add.at` histograms.

**Batched 2-opt with `@guvectorize('(n,n),(n)->(n)')`** on 256 problems x 40 stops:

* Numba gufunc (cpu) 0.0071 s, target='parallel' 0.0035 s, pure Python 0.61 s -> **87x speed-up**.
* Identical tours to the Python reference: True; parallel == cpu: True; all tours valid permutations: True.
* Mean tour length: random 147.48 km -> nearest-neighbour 42.95 km -> **2-opt 38.00 km** (11.20 % saving vs NN).

## Unit IV - Structured arrays, HDF5, memmap, @njit(parallel=True), visualisation (6 marks)

* Structured dtype (37 B/record): `[('rider_idx', '<i4'), ('trip_id', '<i4'), ('ts', '<i8'), ('lat', '<f8'), ('lon', '<f8'), ('speed_kmph', '<f4'), ('city_code', '|i1')]`; field access is a zero-copy view: True.
* HDF5 `/trajectories/<city>/pings` (chunked, gzip+shuffle): 133.25 MB raw -> 49.80 MB on disk, written in 1.94 s; city stats computed chunk-by-chunk.
* `np.memmap` (133.25 MB) block-wise aggregation in 0.37 s; agrees with HDF5: True.

Spatio-temporal grid index (32x32 cells x 15-min buckets, CSR via counting sort, 200 box+time queries per city):

| city | n_pings | cells | build_ms | index_query_ms_avg | brute_force_ms_avg | speedup | results_identical |
|---|---|---|---|---|---|---|---|
| Bengaluru | 941391 | 1378304 | 20.174 | 0.052 | 10.381 | 199.362 | True |
| Mumbai | 945722 | 1379328 | 19.162 | 0.042 | 10.161 | 243.178 | True |
| Delhi | 885346 | 1377280 | 16.897 | 0.043 | 9.537 | 222.129 | True |
| Nagpur | 828809 | 1378304 | 19.973 | 0.040 | 9.208 | 229.614 | True |

Figures: `outputs/figures/route_maps_2opt.png`, `gps_density_speed_grid.png`, `speed_profile_by_hour.png`, `eta_error_distributions.png`, `model_benchmark_mae.png`, `dl_training_curves.png`.

## Unit V - PySpark with geohash partitioning, `sla_audit` wheel, PyTorch vs TensorFlow (6 marks)

* Spark 4.3.0 processed **3,601,268 GPS events**; geohash-7 computed by a native JVM expression from the `sla_audit-1.0.0-py3-none-any.whl` package (shipped to executors via `addPyFile`).
* `repartition(gh5)` + `partitionBy(city, gh5)` -> 49 on-disk partitions; shuffle partition rows {'min': 4, 'max': 599865, 'mean': 240084.53333333333}; ingest+partition 25.98 s.
* Catalyst: `PartitionFilters` present = True, `PushedFilters` present = True; pruned query 0.60 s vs full scan 0.91 s (plans in `data/spark/catalyst_plan_*.txt`).
* RDD `reduceByKey` counts == DataFrame `groupBy` counts: True.

SLA audit (30-min promise) by city:

| city | orders | breach_rate | mean_min | p90_min | total_breach_min |
|---|---|---|---|---|---|
| Bengaluru | 13021 | 0.395 | 30.780 | 56.830 | 96,090.000 |
| Delhi | 13061 | 0.353 | 28.790 | 52.310 | 78,934.500 |
| Mumbai | 13278 | 0.395 | 30.810 | 56.510 | 98,086.000 |
| Nagpur | 13258 | 0.322 | 27.270 | 49.540 | 67,309.400 |

GPS ping-quality audit (window `lag` over rider/trip):

| city | pings | gap_rate | teleport_rate | median_gap_s | p95_implied_kmph |
|---|---|---|---|---|---|
| Bengaluru | 941391 | 0.001 | 0.006 | 20.000 | 16.820 |
| Delhi | 885346 | 0.001 | 0.006 | 20.000 | 17.600 |
| Mumbai | 945722 | 0.001 | 0.006 | 20.000 | 16.770 |
| Nagpur | 828809 | 0.001 | 0.006 | 20.000 | 18.720 |

Spark also produced 26,464 geohash-5 x 15-min speed features consumed by the networks.

**Spatio-temporal ETA network** - GRU over the last 2 h ([8, 2]: zone congestion + Spark geohash speed) + 6 embeddings + 15 numeric features -> MLP, Huber loss, identical in both frameworks.

| framework | params | epochs_run | train_seconds | best_val_mae | test_MAE | test_RMSE | test_R2 |
|---|---|---|---|---|---|---|---|
| pytorch | 21996 | 14 | 41.354 | 2.915 | 2.669 | 4.186 | 0.940 |
| tensorflow | 21996 | 13 | 16.558 | 2.974 | 2.712 | 4.174 | 0.941 |

Correlation between PyTorch and TensorFlow test predictions: 0.9962.

## Final leaderboard (all models, same temporal hold-out)

| model | test_MAE | test_RMSE | test_R2 | test_within_5min |
|---|---|---|---|---|
| HistGradientBoosting | 2.617 | 4.086 | 0.943 | 0.859 |
| PyTorch ST-GRU | 2.669 | 4.186 | 0.941 | 0.856 |
| TensorFlow ST-GRU | 2.712 | 4.174 | 0.941 | 0.851 |
| RandomForest | 2.857 | 4.492 | 0.931 | 0.839 |
| Patsy-logOLS (M2) | 3.014 | 4.814 | 0.921 | 0.835 |
| Patsy-WLS (M2) | 3.402 | 5.306 | 0.904 | 0.806 |
| LinearRegression | 3.627 | 5.245 | 0.906 | 0.770 |
| Patsy-OLS (M2) | 3.644 | 5.242 | 0.907 | 0.770 |
| Ridge+Spline | 3.647 | 5.237 | 0.907 | 0.767 |
| KNN(k=25) | 4.126 | 6.420 | 0.860 | 0.749 |

Best model: **HistGradientBoosting**.

## Rubric coverage

See `README.md` -> *Rubric mapping* for the file-by-file map of every requirement.
