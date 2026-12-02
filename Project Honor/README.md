# Smart Delivery Management: Last-Mile Route Optimization & Courier ETA Prediction

**Course:** Advanced Python for Machine Learning (B.Tech. CSE – Honors in AI & ML)  
**Assignment:** #18 – Last-Mile Delivery Route Optimization & Courier ETA Prediction System  
**Project type:** Educational, reproducible prototype using synthetic data

> This repository is a student-friendly implementation scaffold aligned to the five-unit requirements listed for Assignment #18. It is not a production courier dispatch service. The included dataset is synthetic; no real customer or courier information is used.

## 1. What the project does

The system combines a small dispatch simulator, GPS/traffic/weather data processing, delivery-time prediction, courier route improvement, structured telemetry storage, and a PySpark SLA audit workflow.

The core demo lets you:

1. Generate a reproducible dataset of delivery orders and GPS events.
2. Merge GPS pings with the nearest traffic and weather observations using Pandas `merge_asof`.
3. Train a Scikit-learn regression pipeline to estimate delivery duration from dispatch-time features.
4. Calculate all-pairs Haversine and city-scale Manhattan distance matrices.
5. Improve a hub-to-stops route with a 2-opt local search (Numba `@guvectorize` when Numba is available; readable Python fallback otherwise).
6. Store structured GPS events in HDF5 and NumPy `memmap` files.
7. Build spatial-temporal grid indices and create ETA/route visualizations.
8. (Optional extra) Run a Streamlit dashboard for a small live prediction and route demo. Streamlit is not listed as a required technology in the Assignment #18 rubric.

Optional modules add a PySpark geohash/SLA workflow and a comparison of small LSTM regressors implemented in PyTorch and TensorFlow.

## 2. Repository structure

```text
smart-delivery-eta/
├── app.py                          # Streamlit dashboard
├── pyproject.toml                  # Core project/package configuration
├── requirements.txt                # Core dependencies (installs this project)
├── requirements-spark.txt          # Optional PySpark dependency
├── requirements-torch.txt          # Optional PyTorch dependency
├── requirements-tensorflow.txt     # Optional TensorFlow dependency
├── data/
│   ├── raw/                         # Included synthetic CSV input files
│   └── processed/                   # Generated joined tables, HDF5, memmap, Spark output
├── src/delivery_eta/
│   ├── config.py
│   ├── generate_data.py
│   ├── dispatch.py                  # Hub, Rider, OrderBatch, dispatch validation
│   ├── exceptions.py                # CapacityExceededError and validation errors
│   ├── data_pipeline.py             # File I/O, merge_asof, GroupBy, reshape
│   ├── stats_ml.py                  # Patsy, statsmodels diagnostics, sklearn Pipeline
│   ├── routing.py                   # Haversine/Manhattan, 2-opt Numba kernel
│   ├── numpy_diagnostics.py         # Strided windows and ufunc demonstrations
│   ├── grid_index.py                # Numba spatio-temporal grid indexing
│   ├── storage.py                   # Structured arrays, HDF5, memmap
│   └── visualization.py             # Matplotlib/Seaborn plots
├── spark_sla_audit/                 # Separately packaged SLA audit Python wheel
├── spark_jobs/run_spark_etl.py      # PySpark geohash partition + SLA report
├── deep_learning/                   # Optional PyTorch and TensorFlow LSTM comparison
├── scripts/run_pipeline.py          # Runs the complete core workflow
├── tests/                           # Small checks for routing, dispatch, and SLA rules
├── docs/requirements-mapping.md     # Assignment rubric → implementation map
└── artifacts/                       # Generated model, plots, and reports
```

## 3. Recommended environment

Use **Python 3.11** if possible. Python 3.10 is also supported by the core project. Keep the project in a folder with a short path, for example `C:\Projects\smart-delivery-eta`.

### Windows PowerShell / VS Code setup

The Streamlit interface is an extra demonstration only; the five-unit marks are based on the technologies in `docs/requirements-mapping.md`.

Open the project folder in VS Code, then open **Terminal → New Terminal**.

```powershell
# 1) Create and activate a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, run this once in the current terminal:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 2) Upgrade pip and install core project requirements
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 3) Generate data again (optional; sample data is already included)
python -m delivery_eta.generate_data --orders 600

# 4) Run all core components
python scripts/run_pipeline.py

# 5) Open the dashboard
streamlit run app.py
```

The core run creates output files in `data/processed/`, `artifacts/models/`, `artifacts/plots/`, and `artifacts/reports/`.

### macOS / Linux setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/run_pipeline.py
streamlit run app.py
```

## 4. Optional Unit V: build and run the PySpark SLA audit

The core project can run without Spark. For the distributed ETL/audit demonstration, first install PySpark and build the separate reusable audit package as a `.whl` file.

```powershell
# Activate the same project virtual environment first
python -m pip install -r requirements-spark.txt
python -m pip install build

# Build delivery_sla_audit wheel
python -m build spark_sla_audit

# Install the wheel into the active environment
python -m pip install spark_sla_audit\dist\delivery_sla_audit-0.1.0-py3-none-any.whl

# Run the PySpark ETL from the repository root
python spark_jobs/run_spark_etl.py --input data/processed --orders data/raw/orders.csv --output data/processed/spark_output
```

The job (run the core pipeline or `scripts/prepare_spark_input.py` first) reads the enriched GPS event CSV and order CSV with Spark DataFrames. It then:
- computes a geohash for each GPS point and partitions output by a geohash prefix;
- joins the order SLA fields and applies the reusable audit rule;
- computes a rolling courier-speed feature with a Spark window;
- writes Parquet output and an SLA summary; and
- prints a formatted Catalyst physical plan using `explain("formatted")`.

**Cluster note:** the wheel is built separately to satisfy the package requirement. The source wheel is included at `artifacts/packages/delivery_sla_audit-0.1.0-py3-none-any.whl`; rebuild it from `spark_sla_audit/` if you edit the audit code. On a multi-node Spark cluster, install the wheel in the Python environment on the driver and all worker nodes before submitting the job. A local wheel installation is sufficient for the included local-mode demonstration. A local Spark installation also needs a working Java runtime and `JAVA_HOME`.

### Larger Spark workload (about one million GPS events)

The included 600-order sample creates 3,600 GPS events so the project stays light enough for GitHub. To demonstrate the Spark job at a larger scale, generate a separate dataset with 170,000 orders (six GPS pings per order):

```powershell
python -m delivery_eta.generate_data --orders 170000 --output data/large_spark
python scripts/prepare_spark_input.py --input data/large_spark --output data/processed
python spark_jobs/run_spark_etl.py --input data/processed --orders data/large_spark/orders.csv --output data/processed/spark_output
```

This creates about 1,020,000 GPS events. The larger folder is ignored by Git; do not upload generated bulk data to your class repository. The small sample in `data/raw/` remains the default reproducible demo.

## 5. Optional Unit V: PyTorch vs TensorFlow ETA sequence models

Install the two frameworks separately. They are large packages, so do this only when you are ready to run the comparison.

```powershell
# PyTorch: select the CPU/CUDA command recommended for your computer at pytorch.org
python -m pip install -r requirements-torch.txt

# TensorFlow: Python 3.10/3.11 is recommended
python -m pip install -r requirements-tensorflow.txt

# Run both comparisons; an unavailable framework is skipped with a message
python -m deep_learning.train_compare

# Optional integrated path: train from the Spark-produced, geohash-partitioned Parquet data
python -m deep_learning.train_compare --spark-parquet data/processed/spark_output/gps_by_geohash
```

Each model is a small LSTM regression network. It receives the **first three GPS pings** for an order (latitude, longitude, speed, traffic, weather, and minutes since dispatch) and predicts the eventual delivery duration. Scalers are fitted only on the training split. This is a compact educational comparison, not a claim that the models are production-ready.

The comparison is saved to `artifacts/reports/deep_learning_comparison.json` and the model weights are saved under `artifacts/models/`.

## 6. How to run tests

```powershell
python -m pip install pytest
python -m pytest -q
```

The test suite checks the distance matrix, route start/end constraints, rider capacity validation, and the SLA audit package. It does not replace a full review of the results or a viva explanation.

## 7. Input data

The CSV files under `data/raw/` are synthetic and are generated by `delivery_eta.generate_data`:

| File | Purpose |
|---|---|
| `orders.csv` | Order ID, rider ID, origin/destination, distance, time, target duration, and sample SLA |
| `gps_events.csv` | Timestamped courier GPS pings and speed |
| `traffic_events.csv` | Timestamped traffic-index readings |
| `weather_events.csv` | Timestamped weather severity and condition |

The generator uses a fixed random seed, so the same input records can be reproduced. The small sample has 600 orders and 3,600 GPS pings. The `actual_duration_min` field is the supervised learning target. It is included in the synthetic training data and is used by the PySpark SLA audit.

## 8. Important interpretation notes

- **ETA is a regression estimate:** the selected Scikit-learn pipeline (chosen from Random Forest and HistGradientBoosting comparisons) predicts total delivery duration in minutes. The demo compares it with a 60-minute sample SLA. This SLA is a project setting, not a real courier company policy.
- **Route optimization is approximate:** 2-opt improves the order of a small list of stops using straight-line Haversine distances. It does not query road networks, traffic maps, one-way streets, or live navigation APIs. Manhattan distance is a city-scale approximation from latitude/longitude offsets.
- **Synthetic coordinates:** the demo coordinates are generated around a fixed example hub coordinate and are not live courier locations.
- **Deep learning is optional:** the two frameworks are not required to run the core dashboard. Run both to demonstrate the full framework comparison in Unit V.
- **Spark is optional:** the core ETL and model can be demonstrated locally; the Spark job is a separate Unit V workflow.
- **Performance results must be generated locally:** do not copy placeholder values into a report. Use the metric JSON files created by your run.

## 9. GitHub submission steps

### A. Create a repository on GitHub

1. Sign in to GitHub and select **New repository**.
2. Repository name: `smart-delivery-eta`.
3. Choose **Private** or **Public** according to your instructor's submission rule.
4. Do not initialize another README if you already have this project README locally.
5. Create the repository and copy its HTTPS URL, for example `https://github.com/YOUR-USERNAME/smart-delivery-eta.git`.

### B. Push this project from VS Code terminal

Run these commands from inside the extracted `smart-delivery-eta` folder:

```powershell
git init
git add .
git status
git commit -m "Add Smart Delivery ETA project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/smart-delivery-eta.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username and use the URL of the repository you created. GitHub may open a browser sign-in window for authentication. Never put a password, access token, or API key in this repository.

### C. What to submit

Submit the GitHub repository URL requested by your instructor. Before submitting, check that the repository contains:

- the complete source code and `README.md`;
- `docs/requirements-mapping.md`;
- the included synthetic CSV files in `data/raw/`;
- the PySpark wheel source folder `spark_sla_audit/` and included `.whl` file under `artifacts/packages/`; and
- screenshots or generated metrics only after you have personally run the project.

Do **not** upload `.venv/`, passwords, API keys, or the larger generated `data/large_spark/` folder. The `.gitignore` excludes virtual environments, local model weights, and large processed HDF5/memmap/Spark files; compact JSON/TXT/CSV reports and generated PNG charts are allowed. If your instructor wants screenshots, add only the screenshots you actually captured after running the application.

## 10. What to be ready to explain in viva

1. Why is ETA prediction a regression problem?
2. What is a Pandas `merge_asof`, and why is the timestamp sorted before joining?
3. What is the Haversine formula? Why is it useful for latitude/longitude coordinates?
4. What does a 2-opt swap do, and why is it a local-search heuristic rather than a guaranteed global optimum?
5. What is the role of Numba `@guvectorize` in the route kernel?
6. What is the difference between an HDF5 dataset and a NumPy memory map?
7. Why use a Scikit-learn `Pipeline` and fit preprocessing only on the training split?
8. What does the Breusch-Pagan test check?
9. What is a geohash, and how is it used for spatial partitioning?
10. What is the difference between PyTorch and TensorFlow in the LSTM comparison?

## Academic integrity

Use this repository as a working implementation and learning aid. Run it yourself, inspect the generated output, adapt the project to your instructor's instructions, and make sure you can explain every module. Follow your university's rules about disclosing AI assistance; do not claim that code or results you did not produce or verify were independently created by you.
