# Assignment 18 — Last-Mile Delivery Route Optimisation & Courier ETA Prediction System

**Course:** Advanced Python for Machine Learning (25CS03HT0301) · B.Tech CSE (Honors in AI & ML), Ramdeobaba University, Nagpur
**Domain:** Logistics & Quick-Commerce · **Total:** 30 marks (5 units × 6 marks)

A complete, reproducible system that simulates a quick-commerce delivery fleet in four Indian cities
(Bengaluru, Mumbai, Delhi, Nagpur), optimises multi-stop courier routes, audits delivery SLAs on millions
of GPS events with PySpark, and predicts courier ETAs with statistical, classical-ML and deep-learning models.

> **Results:** every measured number (accuracy, speed-ups, test outcomes) is in **`REPORT.md`**,
> generated automatically from `outputs/results.json` by the pipeline run.

---

## 1. Quick start

```bash
pip install -r requirements.txt          # Java 17+ needed for PySpark
python run_pipeline.py --quick           # smoke run, ~2 min
python run_pipeline.py                   # full run: 14 days, ~50k orders, ~2M GPS events (~8-10 min on 2 cores)
python run_pipeline.py --replicate 3     # stress test: multiplies GPS events inside Spark (~6M)
python run_pipeline.py --stages unit3,unit4   # re-run individual stages
python -m pytest -q tests packages/sla_audit/tests   # 27 unit tests
```

Pipeline stages: `unit1 → unit2 → unit3 → unit4 → unit5_spark → unit5_dl → report`.
Each stage writes its artefacts to `data/` + `outputs/` and its metrics to `outputs/results.json`.

## 2. Project layout

```
lastmile_eta/
├── run_pipeline.py                 # entry point (CLI)
├── REPORT.md                       # auto-generated technical report with all results
├── src/lastmile/
│   ├── config.py                   # paths, seeds, cities, scale knobs (SimConfig / RunConfig)
│   ├── exceptions.py               # LastMileError → CapacityExceededError, InvalidCoordinateError, DataFeedError ...
│   ├── entities.py                 # GeoPoint, Rider(ABC)+subclasses, RiderFactory, Order, OrderBatch, Hub
│   ├── feeds.py                    # synthetic 15-min zone traffic & hourly weather feeds
│   ├── simulator.py                # FleetSimulator: dispatch waves, trips, GPS emission
│   ├── io_utils.py                 # validated feed I/O, atomic writes, JSON config
│   ├── wrangling.py                # merge_asof spatio-temporal joins, reshapes, GroupBy chains
│   ├── modeling.py                 # Patsy formulas, statsmodels diagnostics, sklearn pipelines
│   ├── vectorized.py               # broadcasting / ufunc.outer distances, strides, ufunc methods, @vectorize
│   ├── routing_numba.py            # batched 2-opt + nearest-neighbour @guvectorize kernels
│   ├── storage.py                  # structured dtypes, HDF5 store, np.memmap out-of-core
│   ├── spatial_index.py            # @njit(parallel=True) spatio-temporal grid index (CSR)
│   ├── viz.py                      # Matplotlib route/density maps, Seaborn error distributions
│   ├── spark_pipeline.py           # PySpark: geohash partitioning, Catalyst, RDD, SLA audit, features
│   ├── dl_data.py                  # shared tensors (sequence + numeric + categorical)
│   ├── eta_torch.py / eta_tf.py    # identical spatio-temporal ETA nets in PyTorch and TF/Keras
│   ├── pipeline.py                 # orchestrator
│   └── report.py                   # REPORT.md generator
├── packages/sla_audit/             # standalone PySpark package → built into a .whl
│   ├── pyproject.toml
│   ├── src/sla_audit/{geohash.py, audit.py}
│   └── tests/
├── tests/                          # pytest suite, one file per unit
├── data/                           # generated: raw feeds, parquet, HDF5, memmap, Spark partitions
└── outputs/{figures, tables, models, results.json}
```

## 3. Rubric mapping (where every requirement is implemented)

### Unit I [6] — OOP, File I/O, Exceptions & Pandas
| Requirement | Implementation |
|---|---|
| OOP dispatch & fleet simulation with **Hub, Rider, OrderBatch** | `entities.py`: `Hub.dispatch_wave`, abstract `Rider` (ABC, abstract properties) → `BicycleRider`/`ScooterRider`/`CargoEBikeRider`; `OrderBatch` container (`__len__`, `__iter__`, `__contains__`, `reorder`); `simulator.FleetSimulator` drives trips |
| Class hierarchy / factories | `RiderFactory` with `@RiderFactory.register(kind)` registry decorator |
| Custom **`CapacityExceededError`** | `exceptions.py`; raised by `OrderBatch.add` (count **and** weight limits), caught in `Hub.dispatch_wave` to open a new batch; split count reported |
| Other exceptions | `InvalidCoordinateError` (GeoPoint validation, service-area filter), `DataFeedError` (missing/corrupt/mis-schema'd feeds), `NoRiderAvailableError` |
| File I/O | `io_utils.py`: atomic writes via context manager, schema-validated `read_feed`, JSON config round-trip, CSV + Parquet |
| **Pandas spatio-temporal joins** GPS ⨝ traffic ⨝ weather | `wrangling.enrich_pings`: spatial key (zone from lat/lon) + `merge_asof(by=[city, zone])` with traffic (15-min tolerance) and `merge_asof(by=city)` with weather (1 h); `build_model_frame` repeats it at dispatch time plus a validated many-to-one relational merge |
| Reshape, GroupBy method chaining | `speed_profile` (`groupby().agg` named aggregations → `pivot_table` → `melt` → `unstack`), `rider_kpis`; all written as `.pipe/.assign/.query` chains |

### Unit II [6] — Patsy, statsmodels & scikit-learn
| Requirement | Implementation |
|---|---|
| Patsy formulas with **distance splines** | `bs(distance_km, df=5)` and natural `cr(distance_km, df=5, constraints='center')` with fixed boundary knots |
| **Peak-hour interactions** | `is_peak:bs(distance_km, df=3)` (peak-specific curvature) and `C(peak_period):congestion` |
| **Weather contrasts** (+ other contrasts) | `C(weather, Treatment('clear'))`, `C(rider_type, Sum)`, `C(city, Helmert)` |
| Leak-free design matrices | temporal split; `patsy.build_design_matrices` replays train-time knots on test |
| Model comparison | AIC/BIC/adj-R² table, nested **F-test** spline vs linear |
| **Diagnose heteroskedasticity** in statsmodels | Breusch–Pagan, White, Goldfeld–Quandt (sorted by distance); remedies: HC3 robust SEs, FGLS/WLS, log-model with Duan smearing |
| Time-series diagnostics | SARIMAX on hourly mean duration with ADF and Ljung–Box |
| **Benchmark scikit-learn regressors** | `Pipeline(ColumnTransformer → model)` for Linear, Ridge+SplineTransformer, KNN, RandomForest, HistGradientBoosting; `GroupKFold` by day; test MAE/RMSE/R²/within-5-min and timings |

### Unit III [6] — Advanced NumPy, Strides, ufuncs & Numba
| Requirement | Implementation |
|---|---|
| All-pairs **Haversine** via **multi-axis broadcasting** | `haversine_matrix` on `(…, n)` → `(…, n, n)`; all cities at once `(C, n, n)`; hubs × drops `(C, H, N)` via `cross_haversine` |
| All-pairs **Manhattan** + **`ufunc.outer`** | `manhattan_matrix` (`np.subtract.outer`), `haversine_outer` (`np.subtract.outer`, `np.multiply.outer`) |
| Strides, C/F order | `stride_report` (C vs F strides, transposes as views), zero-copy `as_strided` windows for rolling GPS speed |
| ufunc methods | `np.add.reduceat` (route lengths), `np.add.accumulate` (stop ETAs), `np.maximum.accumulate` (clock repair), `np.add.at` (histograms) |
| Numba `@vectorize` | `haversine_ufunc` — compiled scalar kernel promoted to a broadcasting ufunc |
| **Batched 2-opt kernel with `@guvectorize`** | `routing_numba.two_opt_gu` layout `(n,n),(n)->(n)` over `D[B,n,n]`; `target='parallel'` variant; `nearest_neighbour_gu` initial tours; verified identical to a pure-Python reference and benchmarked |

### Unit IV [6] — Structured Arrays, @njit, Memmap/HDF5 & Viz
| Requirement | Implementation |
|---|---|
| Structured arrays | `GPS_DTYPE` / `RIDER_DTYPE` records; field views |
| **Multi-city GPS trajectory logs in HDF5** | `/trajectories/<city>/pings` chunked + gzip + shuffle, rider tables, group attributes, chunk-wise out-of-core stats; index stored under `/index/<city>` |
| np.memmap | blocked write and block-wise aggregation; cross-checked with HDF5 |
| **Spatio-temporal grid indexing in `@njit`** | `spatial_index.py`: `compute_cell_ids` (`parallel=True`, `prange`), race-free `parallel_histogram`, CSR `build_csr`, `query_box`; verified identical to brute force + speed-up |
| **Matplotlib route maps** | `outputs/figures/route_maps_2opt.png` (NN vs 2-opt per city), `gps_density_speed_grid.png`, `speed_profile_by_hour.png` |
| **Seaborn ETA error distributions** | `eta_error_distributions.png` (KDE by model, box by weather, violin by period, heteroskedastic residual spread) |

### Unit V [6] — PySpark (.whl) & Deep Learning
| Requirement | Implementation |
|---|---|
| **Millions of GPS events in PySpark** | `spark_pipeline.py` on ~2M simulated events (`--replicate N` for more) |
| **Geohash partitioning** | geohash-7 computed by a **native JVM expression** (bit interleave + base-32 lookup, no Python UDF), `repartition(gh5)` + `partitionBy(city, gh5)` on disk |
| Catalyst plan inspection | `explain('formatted' / 'extended')` saved to `data/spark/catalyst_plan_*.txt`; PartitionFilters / PushedFilters verified; pruned vs full scan timing |
| RDD API | `rdd.map(...).reduceByKey(add)` cross-checked against DataFrame `groupBy` |
| **Custom PySpark SLA audit package (.whl)** | `packages/sla_audit` (pyproject) → `python -m build --wheel` → `pip install` + `sparkContext.addPyFile`; `SLAAuditor`: window-`lag` ping-quality (gaps, teleports), order SLA breaches, breach summaries by city/hour/geohash, rider scorecards |
| **PyTorch vs TensorFlow spatio-temporal ETA network** | same architecture in both: GRU over the last 2 h of zone congestion + Spark geohash speed, 6 embeddings, numeric branch → MLP; Huber loss, Adam, LR-on-plateau, early stopping; compared on params, time, MAE/RMSE/R² |

## 4. Design notes

* **Synthetic but causal data.** The simulator has a known ground truth: speed falls with zone
  congestion and weather; leg-time noise grows with distance (deliberate heteroskedasticity); GPS has
  noise, 2 % packet loss, tunnel blackouts and multipath jumps so the audit has something to find.
* **No leakage.** Temporal split (last 25 % of days held out); `GroupKFold` by day inside train;
  spline knots and all scalers/encoders fitted on train only; DL sequences use only 15-min buckets
  strictly before dispatch.
* **Reproducibility.** One seed (`SimConfig.seed = 18`) drives every generator; config is saved to
  `data/raw/sim_config.json`; `outputs/results.json` + `REPORT.md` regenerate from one command.
