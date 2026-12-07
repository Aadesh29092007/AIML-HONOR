# HOW TO RUN: Last-Mile Delivery Route Optimization & ETA Prediction

This guide explains **how to set up the project, how to run it, what output to expect, what to do when something goes wrong**, and **how to submit it on GitHub**. Follow the steps in order.

Project folder name: `lastmile-eta` (you get this folder after extracting the zip).

---

## 0. The project at a glance

The project simulates a delivery company (3 cities, 6 hubs, bike and scooter riders). The code does the following:

1. Generates synthetic orders and GPS data.
2. Groups orders into capacity-limited batches for riders (OOP).
3. Predicts delivery time (ETA) with statistics and machine learning.
4. Shortens delivery routes with the 2-opt algorithm.
5. Stores the GPS data in HDF5 and builds a fast spatio-temporal grid index.
6. Audits millions of GPS rows with PySpark and packages the audit code as a `.whl`.
7. Trains an ETA neural network in both PyTorch and TensorFlow and compares them.

One command runs everything: `python run_all.py`

---

## 1. What must be installed first

| Requirement | Why it is needed | How to check |
|---|---|---|
| **Python 3.10, 3.11 or 3.12** | Numba, TensorFlow and PySpark all work together in this range. Python 3.13 may cause problems with TensorFlow or Numba | `python --version` (on Windows: `py --version`) |
| **Java 11, 17 or 21** | PySpark needs Java (only for the Spark stage) | `java -version` |
| **Git** | To submit on GitHub | `git --version` |
| About 3 GB free RAM and 2 GB disk | For the `full` scale run | |

> **On Windows and Spark gives trouble?** Use WSL (Ubuntu) or Google Colab (see Section 9). Spark on Windows needs Hadoop `winutils`, which is often a hassle.

---

## 2. Setup (first time only)

Extract the zip, then open a terminal or PowerShell inside the folder:

```bash
cd lastmile-eta
```

### 2.1 Create a virtual environment

**Mac / Linux / WSL:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\activate
```
(If you see "running scripts is disabled", run `Set-ExecutionPolicy -Scope Process RemoteSigned` and activate again.)

Once activated, your prompt shows `(.venv)`. **You must activate it again in every new terminal.**

### 2.2 Install the libraries

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This can take 5 to 15 minutes (torch and tensorflow are large). Afterwards, verify:

```bash
python -c "import numpy, pandas, sklearn, statsmodels, patsy, numba, h5py, pyspark, torch, tensorflow; print('all OK')"
```

If it prints `all OK`, continue. If a library fails, see Section 8 (Troubleshooting).

---

## 3. How to run

### Step A: Run `tiny` first (smoke test, about 1 to 3 minutes)

```bash
python run_all.py --scale tiny
```

This generates a very small dataset and runs **all stages**. It confirms that your setup works. At the end you get a status table:

```
=== status ====================================================
simulate   ok          0.1s
etl        ok          0.1s
stats      ok          ...
...
```

Every line should say `ok`. If a stage says `FAILED`, its error appears above in the traceback (see Section 8).

### Step B: Then run `small` (about 5 to 15 minutes)

```bash
python run_all.py --scale small
```

About 400 thousand GPS pings. Good enough for development and screenshots.

### Step C: For the final submission run `full` (about 20 to 45 minutes)

```bash
python run_all.py --scale full
```

About **2.8 million GPS pings**. The assignment says "millions of events", so do the final run with `full`. If your laptop hangs or shows `MemoryError`, stay with `small` and mention in the README that the scale was reduced because of laptop limits.

### To save time

```bash
python run_all.py --scale full --epochs 15        # fewer deep-learning epochs
python run_all.py --scale full --skip spark dl    # run Spark and DL separately later
```

### Running only some stages (useful after fixing an error)

```bash
python run_all.py --stages etl ml
python run_all.py --stages spark dl viz summary
```

Stages always run in this fixed order, no matter how you list them:
`simulate, etl, stats, ml, routing, storage, spark, dl, viz, summary`

> **Important:** when you run stages selectively, the output of earlier stages (in the `data/` folder) must already exist. So do one complete run first.

---

## 4. What each stage does and which files it creates

| Stage | Unit | What it does | Output files |
|---|---|---|---|
| `simulate` | - | Creates hubs, riders, trips, GPS pings, traffic and weather feeds (a few GPS lines are deliberately corrupted) | `data/raw/*.csv`, `riders.json`, `meta.json` |
| `etl` | I | Reads the GPS log (context manager), joins traffic and weather with pandas `merge_asof` | `data/processed/trip_features.csv`, `pings_clean.npy`, `etl_report.json` |
| `stats` | II | Patsy formula plus statsmodels OLS, Breusch-Pagan test, robust standard errors | `reports/ols_summary.txt`, `ols_diagnostics.json`, `residual_spread_by_distance.csv` |
| `ml` | II | Time-series cross-validation benchmark of Ridge, RandomForest, HistGradientBoosting | `reports/model_benchmark.csv`, `holdout_predictions.csv` |
| `routing` | III, I | Dispatch simulation, Haversine matrix (broadcasting), 2-opt (`@guvectorize`), benchmarks | `reports/routing_results.csv`, `numpy_benchmarks.csv`, `route_sample.json` |
| `storage` | IV | HDF5 store, memmap, `@njit` grid index, speed benchmarks | `data/processed/pings.h5`, `reports/storage_benchmark.csv`, `grid_index_benchmark.csv` |
| `spark` | V | Builds the `.whl` package, runs the PySpark job (quality report, SLA report, geohash partitions) | `dist/sla_audit-0.1.0-py3-none-any.whl`, `reports/spark/*`, `data/processed/geohash_speed_profile.csv` |
| `dl` | V | PyTorch vs TensorFlow ETA network | `reports/dl_comparison.csv`, `figures/dl_learning_curves.png` |
| `viz` | IV | All the figures | `reports/figures/*.png` |
| `summary` | - | Headline numbers of the whole run in one place | `reports/SUMMARY.md` |

**Open `reports/SUMMARY.md` first.** It gives the overview of the whole run.

---

## 5. What to check after a run (checklist)

These files should exist in `reports/`:

- [ ] `SUMMARY.md` (opens and shows tables)
- [ ] `model_benchmark.csv` (HistGradientBoosting MAE is far lower than `mean_baseline`)
- [ ] `ols_summary.txt` and `ols_diagnostics.json` (Breusch-Pagan p-value is shown)
- [ ] `routing_results.csv` (`improvement_pct` is positive, meaning 2-opt beats nearest-neighbour)
- [ ] `numpy_benchmarks.csv` (broadcasting much faster than the loop, Numba faster than pure Python)
- [ ] `storage_benchmark.csv` and `grid_index_benchmark.csv` (`results_match` is True)
- [ ] `spark/quality_report.json`, `spark/sla_report.csv`, `spark/catalyst_plan_*.txt`
- [ ] `dl_comparison.csv` (rows for both PyTorch and TensorFlow)
- [ ] `figures/` with 5 to 6 PNGs: `route_map_nn_vs_2opt.png`, `eta_error_panels.png`, `ols_heteroskedasticity.png`, `speed_heatmap.png`, `numpy_benchmarks.png`, `dl_learning_curves.png`

Also run the tests:

```bash
pytest
```
All tests should pass (a few may be skipped if a library is missing).

---

## 6. Folder map (what lives where)

```
lastmile-eta/
├── run_all.py                  <- the whole project in one command
├── requirements.txt
├── README.md                   <- technical README (rubric mapping, architecture)
├── README_HOW_TO_RUN.md        <- this guide
├── src/lastmile/
│   ├── models.py, exceptions.py, io_utils.py, fleet.py, etl.py   (Unit I)
│   ├── stats_models.py, ml_benchmark.py                          (Unit II)
│   ├── geo.py, vectorized.py, routing.py                         (Unit III)
│   ├── storage.py, grid_index.py, viz.py                         (Unit IV)
│   ├── dl/ (data, torch_model, keras_model, compare)             (Unit V)
│   └── simulator.py, config.py
├── spark_audit/                <- the Spark package that becomes the .whl
├── spark_jobs/run_spark_pipeline.py
├── tests/
├── data/       (generated data, NOT pushed to GitHub)
├── reports/    (results and figures, these SHOULD be pushed)
└── docs/SUBMISSION_GUIDE.md
```

---

## 7. Running Spark manually (optional)

`run_all.py` does this for you, but to understand it:

```bash
# 1) build the wheel
pip wheel ./spark_audit --no-deps -w dist

# 2) run the job
python spark_jobs/run_spark_pipeline.py --wheel dist/sla_audit-0.1.0-py3-none-any.whl --cutoff-ts 1773000000

# To skip writing Parquet (if it fails on Windows):
python spark_jobs/run_spark_pipeline.py --wheel dist/sla_audit-0.1.0-py3-none-any.whl --no-parquet
```

It also works through `spark-submit`:
```bash
spark-submit --py-files dist/sla_audit-0.1.0-py3-none-any.whl spark_jobs/run_spark_pipeline.py
```

---

## 8. Troubleshooting

| Error / problem | What to do |
|---|---|
| `ModuleNotFoundError: No module named 'statsmodels'` (or numba, h5py, ...) | Is the venv activated? Run `pip install -r requirements.txt` again |
| `pip install numba` or `tensorflow` fails | Check your Python version. If it is 3.13, create a new venv with Python **3.11 or 3.12** |
| Numba compile error / numpy version conflict | `pip install -U numba numpy`; if that fails, use a Python 3.11 venv |
| `Java gateway process exited` / `JAVA_HOME is not set` | Install JDK 17, check `java -version`, set `JAVA_HOME` |
| Spark on Windows: `winutils` / `HADOOP_HOME` error | Use WSL or Colab, or run the job with `--no-parquet` (Section 7) |
| `pip wheel` fails (no internet / build isolation) | `pip install setuptools wheel`, then `pip wheel ./spark_audit --no-deps --no-build-isolation -w dist` |
| `MemoryError` or the laptop hangs | Use `--scale small` |
| `[dl] skipping tensorflow/keras` message | TensorFlow is not installed. Install it under Python 3.11/3.12, then run `python run_all.py --stages dl viz summary` |
| One stage shows `FAILED` | The other stages keep running. Fix the error, then rerun only that stage: `python run_all.py --stages <name>` |
| `FileNotFoundError: ... trip_features.csv` | Run `simulate` and `etl` first (`python run_all.py --stages simulate etl`) |
| Results differ between runs? | The seed is fixed (42), so the data is the same. Deep-learning results can vary slightly |

**Small library-version errors may appear on the first run.** The statsmodels, Numba, HDF5, Spark and deep-learning parts could not be installed in my testing environment, so I did not run them. If any stage fails, copy the full traceback and send it, and it can be fixed.

---

## 9. Running on Google Colab (if your laptop is weak or Spark fails on Windows)

1. Open colab.research.google.com and create a new notebook.
2. Upload `lastmile-eta.zip` using the Files icon on the left.
3. Run these cells:
```python
!unzip -q lastmile-eta.zip
%cd lastmile-eta
!java -version
!pip install -q -r requirements.txt
!python run_all.py --scale small
```
4. After the run, download the `reports/` folder (zip it first with `!zip -r reports.zip reports` and download from the Files panel).

Colab usually has Java already. The Colab runtime's Python version can differ, so if a library gives an error, send it over.

---

## 10. Submitting on GitHub

Full detail is in `docs/SUBMISSION_GUIDE.md`. Short version:

1. On github.com create a **New repository** named `lastmile-eta`. Do **not** tick README or .gitignore.
2. First run `python run_all.py --scale full` (or `small`) so `reports/` contains your own results.
3. In the project folder:
```bash
git init -b main
git add .
git commit -m "Last-mile ETA project"
git remote add origin https://github.com/<your-username>/lastmile-eta.git
git push -u origin main
```
4. GitHub does not accept your account password on push. Use the browser login, `gh auth login`, or a **Personal Access Token** (GitHub > Settings > Developer settings > Tokens).
5. Open the repo page and check: the README shows up, and `reports/` and `reports/figures/` contain files. `data/` should hold only `.gitkeep` files (the large data is ignored on purpose, that is fine).
6. Copy the repo link into the **"Submission link"** column of the class sheet, in your own row. Keep the repo **Public**, or keep it Private and add your instructor as a collaborator.

---

## 11. What to understand for the viva

Read the code once and make sure you can explain at least these points:

| Unit | What to understand |
|---|---|
| I | When and why `CapacityExceededError` is raised. Which two limits `OrderBatch.add` checks. What the `PingReader` context manager does with corrupt lines |
| I | What `merge_asof` is, and why "backward" direction and a 90-minute tolerance |
| II | What the spline (`bs`), the interaction (`*`) and `Treatment` vs `Sum` coding mean in the Patsy formula |
| II | What heteroskedasticity is, what Breusch-Pagan tests, and how HC3 and the log-model deal with it |
| II | Why time-series cross-validation is better than a random split (data leakage) |
| III | How the Haversine matrix is built by broadcasting (`lat[:, None]` vs `lat[None, :]`) |
| III | The 2-opt swap condition (`delta < 0`) and the `@guvectorize` layout `(n,n),(n)->(n)` |
| IV | Structured dtype and HDF5 chunking/compression; the counting-sort (CSR) idea behind the grid index |
| V | What geohash partitioning is; how a `.whl` package is built and loaded into Spark; what `Window` and `Exchange` mean in the Catalyst plan |
| V | Why PyTorch and Keras use the same architecture, split and seed |

---

## 12. Quick commands cheat-sheet

```bash
# setup (once)
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# run
python run_all.py --scale tiny        # check
python run_all.py --scale small       # development
python run_all.py --scale full        # final

# partial
python run_all.py --stages etl ml viz summary
python run_all.py --scale full --skip spark dl

# tests
pytest

# submit
git init -b main && git add . && git commit -m "Last-mile ETA project"
git remote add origin https://github.com/<username>/lastmile-eta.git
git push -u origin main
```

If you get stuck on any step, copy the full error text and send it over.
