# Last-Mile Delivery Route Optimization & Courier ETA Prediction System

Advanced Python for Machine Learning (25CS03HT0301) - Cross-Unit Project, **Assignment 18** (30 marks).

A synthetic quick-commerce operation (3 cities, 6 hubs, riders on bikes and scooters) is simulated end to end:
orders arrive, a dispatcher groups them into capacity-limited batches, routes are optimised, delivery times are
predicted, GPS logs are stored at scale and audited in PySpark, and two deep-learning frameworks are compared.

```mermaid
flowchart LR
    SIM[simulator.py<br/>hubs, riders, trips, GPS pings,<br/>traffic and weather feeds] --> ETL
    ETL[Unit I<br/>models.py, fleet.py, io_utils.py, etl.py] --> STATS
    ETL --> STORE
    ETL --> SPARK
    STATS[Unit II<br/>stats_models.py, ml_benchmark.py] --> VIZ
    ETL --> ROUTE[Unit III<br/>geo.py, vectorized.py, routing.py]
    ROUTE --> VIZ
    STORE[Unit IV<br/>storage.py, grid_index.py, viz.py] --> VIZ
    SPARK[Unit V<br/>spark_audit wheel + spark_jobs] --> DL
    ETL --> DL[Unit V<br/>PyTorch vs TensorFlow/Keras]
    DL --> VIZ[reports/ + figures/]
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # Python 3.10 - 3.12 recommended
python run_all.py --scale small                          # ~0.4 M GPS pings, a few minutes
python run_all.py --scale full                           # ~2.8 M GPS pings ("millions of events")
pytest                                                   # unit tests
```

Useful variants: `--stages etl ml routing` (run only some stages), `--skip spark dl`, `--epochs 15`,
`--scale tiny` (seconds, for a smoke test). Every stage writes to `data/processed/` and `reports/`; a failing
stage is reported and the run continues. `reports/SUMMARY.md` collects the headline numbers of a run.

**PySpark needs Java 11/17/21.** On Windows use WSL or Google Colab (Hadoop `winutils` problems otherwise).
If `pip wheel` cannot reach the internet, run it once with `--no-build-isolation`.

## Where each rubric item lives

| Unit | Required deliverable | Implementation |
|---|---|---|
| **I** (6) | OOP dispatch / fleet simulation: `Hub`, `Rider`, `OrderBatch` | `models.py` (ABC `Vehicle` -> `Bike`/`Scooter`, `Rider.from_record` factory, `__slots__` dataclass `Order`, container protocol on `OrderBatch`), `fleet.py` (windowed dispatch simulation) |
| | custom `CapacityExceededError` | `exceptions.py`; raised by `OrderBatch.add` for stop count *and* weight; caught in `Hub.dispatch` |
| | file I/O with exceptions | `io_utils.PingReader` - context manager, skips/counts corrupt GPS lines, strict mode raises `MalformedPingError` |
| | Pandas spatial-temporal joins of pings with traffic and weather | `etl.enrich_pings` - `merge_asof` by (city, zone) and city with a 90-minute tolerance, single method chain; `etl.build_trip_features` for the leak-free modelling table; GroupBy + pivot summaries |
| **II** (6) | Patsy: distance splines, peak-hour interaction, weather contrasts | `stats_models.FORMULA` = `bs(distance_km, df=4) * C(is_peak) + C(weather, Treatment('clear')) + ...`; Treatment vs Sum coding in `weather_contrasts` |
| | heteroskedasticity in statsmodels | Breusch-Pagan, HC3 robust SEs, log-model refit, residual spread by distance bin (`stats_models.py`) |
| | benchmark scikit-learn regressors | `ml_benchmark.py` - Pipelines (scaler + one-hot inside), `TimeSeriesSplit`, chronological hold-out; Ridge, RandomForest, HistGradientBoosting vs mean baseline |
| **III** (6) | all-pairs Haversine + Manhattan via broadcasting and `ufunc.outer` | `geo.haversine_matrix` (works on `(n,)` and `(B, n)` via `[..., :, None]`), `geo.manhattan_matrix` (`np.subtract.outer`), batched variant |
| | strides, ufunc methods, memory order | `vectorized.py`: `as_strided`/`sliding_window_view` zero-copy windows, `np.add.reduceat` path lengths, `np.add.accumulate`, C- vs F-order benchmark |
| | batched 2-opt with `@guvectorize` | `routing.two_opt_kernel` (`"(n,n),(n)->(n)"`), `optimise_routes`, `evaluate_batches`, pure-Python reference for tests/benchmarks |
| **IV** (6) | structured HDF5 multi-city GPS store | `storage.PING_DTYPE`, `write_hdf5` -> `/<city>/<date>` chunked + LZF datasets; `np.memmap` alternative; storage benchmark |
| | `@njit` spatio-temporal grid index | `grid_index.py` - `@njit(parallel=True)` key computation, counting-sort CSR index, scan-vs-index benchmark |
| | Matplotlib route maps, Seaborn ETA errors | `viz.py` - NN vs 2-opt route map, 4-panel ETA error figure, OLS residual plot, speed heat-map |
| **V** (6) | PySpark on millions of GPS events with geohash partitioning | `spark_jobs/run_spark_pipeline.py`; geohash built from native column expressions (`sla_audit/geohash.py`), `repartition("city","geohash")` + `partitionBy` Parquet |
| | custom PySpark SLA audit package as `.whl` | `spark_audit/` (`pyproject.toml`) - `sla_audit` with schema, quality report, cleaning, window features, SLA report; built by `pip wheel` and loaded with `--py-files`/`addPyFile` |
| | Catalyst plan inspection | `reports/spark/catalyst_plan_*.txt` (`explain("formatted")`) |
| | PyTorch vs TensorFlow ETA network | `dl/` - identical embedding + MLP architecture, loss, split and seed in `torch_model.py` and `keras_model.py`; `compare.py` adds a gradient-boosting reference |

## The synthetic data (and why it is a fair test)

The generator (`simulator.py`) draws delivery times from an explicit process, so the models have real structure to find:

```
duration = road_km / speed * 60 * traffic(city, zone, hour) * weather_multiplier + service_time + noise
noise ~ N(0, 0.35 * distance_km ** 1.3)          # variance grows with distance -> heteroskedasticity
```

* Traffic and weather reach the models only through **hourly feeds** published slightly late (weather at :05), so the
  as-of join and its tolerance matter.
* About 0.05 % of GPS lines are deliberately corrupted (truncated, impossible latitude, garbled timestamp, missing value)
  to exercise the Python reader and the Spark quality report.
* **No leakage:** the realised road distance is dropped from the modelling table, scalers live inside Pipelines,
  cross-validation and the DL split are chronological, and the Spark speed profile used by the DL stage is computed
  from pings **before** the training cut-off only.

## Outputs

* `reports/SUMMARY.md` - headline tables of the latest run
* `reports/model_benchmark.csv`, `ols_summary.txt`, `ols_diagnostics.json`, `residual_spread_by_distance.csv`
* `reports/routing_results.csv`, `numpy_benchmarks.csv`, `storage_benchmark.csv`, `grid_index_benchmark.csv`
* `reports/spark/` - quality report, SLA report, motion audit, Catalyst plans
* `reports/dl_comparison.csv` and `reports/figures/*.png`

## Limitations

Data are synthetic and trips are single-drop (the dispatch simulation builds multi-stop batches separately, and
those are what the routing kernel optimises); a rider can appear in overlapping trips in the GPS log; roads are
modelled by a constant detour factor rather than a street graph; 2-opt is a local search, not an exact solver.
