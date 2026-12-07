# HOW TO RUN: Last-Mile Delivery Route Optimization & ETA Prediction

Ye guide bataati hai ki project **kaise setup karna hai, kaise run karna hai, kya output aayega, error aaye to kya karna hai**, aur **GitHub par kaise submit karna hai**. Pehle se aakhir tak ek-ek step follow karo.

Project folder ka naam: `lastmile-eta` (zip extract karne ke baad ye folder milega).

---

## 0. Project ek nazar me

Ye project ek delivery company simulate karta hai (3 cities, 6 hubs, bike/scooter riders). Code ye sab karta hai:

1. Fake (synthetic) orders aur GPS data banata hai.
2. Orders ko riders me batches me baantta hai (OOP).
3. Delivery time (ETA) predict karta hai (statistics + ML).
4. Delivery route ko 2-opt algorithm se chhota karta hai.
5. GPS data ko HDF5 me store karta hai aur fast grid-index banata hai.
6. PySpark se millions of GPS rows ka audit karta hai aur ek `.whl` package banata hai.
7. PyTorch aur TensorFlow dono se ETA neural network train karke compare karta hai.

Ek hi command sab chala deti hai: `python run_all.py`

---

## 1. Pehle ye cheezein install honi chahiye

| Cheez | Kyun chahiye | Kaise check karein |
|---|---|---|
| **Python 3.10, 3.11 ya 3.12** | Numba, TensorFlow aur PySpark teeno ek saath isi range me chalte hain. Python 3.13 par TensorFlow/Numba problem de sakte hain | `python --version` (Windows par `py --version`) |
| **Java 11, 17 ya 21** | PySpark ko Java chahiye (sirf Spark stage ke liye) | `java -version` |
| **Git** | GitHub par submit karne ke liye | `git --version` |
| ~3 GB free RAM, ~2 GB disk | `full` scale ke liye | |

> **Windows user ho aur Spark me dikkat aaye?** WSL (Ubuntu) use karo ya Google Colab (neeche Section 9 dekho). Windows par Spark ko Hadoop `winutils` ka jhanjhat hota hai.

---

## 2. Setup (sirf pehli baar)

Zip extract karo, phir terminal/PowerShell me us folder me jao:

```bash
cd lastmile-eta
```

### 2.1 Virtual environment banao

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
(Agar "running scripts is disabled" error aaye: `Set-ExecutionPolicy -Scope Process RemoteSigned` chalao, phir dobara activate karo.)

Activate hone par terminal me `(.venv)` dikhega. **Har naye terminal me activate dobara karna padega.**

### 2.2 Libraries install karo

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Isme 5 to 15 minute lag sakte hain (torch aur tensorflow bade hain). Install ke baad check karo:

```bash
python -c "import numpy, pandas, sklearn, statsmodels, patsy, numba, h5py, pyspark, torch, tensorflow; print('sab OK')"
```

Agar `sab OK` aaya to aage badho. Agar koi library fail hui to Section 8 (Troubleshooting) dekho.

---

## 3. Run karne ka tareeka

### Step A: Pehle `tiny` run karo (smoke test, ~1 se 3 minute)

```bash
python run_all.py --scale tiny
```

Ye chhota data banata hai aur **saare stages** chalata hai. Isse pata chal jaata hai ki tumhara setup sahi hai. Aakhir me ek status table aayegi:

```
=== status ====================================================
simulate   ok          0.1s
etl        ok          0.1s
stats      ok          ...
...
```

Sab `ok` hone chahiye. Agar koi `FAILED` hai to us stage ka error upar traceback me dikhega (Section 8 dekho).

### Step B: Phir `small` run karo (~5 se 15 minute)

```bash
python run_all.py --scale small
```

Lagbhag 4 lakh GPS pings. Development aur screenshots ke liye ye kaafi hai.

### Step C: Final submission ke liye `full` run karo (~20 se 45 minute)

```bash
python run_all.py --scale full
```

Lagbhag **28 lakh (2.8 million) GPS pings**. Assignment me "millions of events" likha hai, isliye final run `full` se karo. Agar laptop hang ho ya `MemoryError` aaye to `small` par hi ruk jao aur README me likh do ki laptop ki wajah se scale kam rakha.

### Time kam karna ho to

```bash
python run_all.py --scale full --epochs 15        # DL training ke epochs kam
python run_all.py --scale full --skip spark dl    # Spark aur DL baad me alag se chalao
```

### Sirf kuch stages chalana (error fix karne ke baad kaam aata hai)

```bash
python run_all.py --stages etl ml
python run_all.py --stages spark dl viz summary
```

Stages hamesha is order me chalte hain, chahe tum command me kisi bhi order me likho:
`simulate, etl, stats, ml, routing, storage, spark, dl, viz, summary`

> **Zaroori:** `--stages` se alag-alag chalate waqt pichhle stages ka output (`data/` folder me) maujood hona chahiye. Isliye pehle ek baar poora run kar lo.

---

## 4. Har stage kya karta hai aur kaunsi file banati hai

| Stage | Unit | Kya karta hai | Output files |
|---|---|---|---|
| `simulate` | - | Hubs, riders, trips, GPS pings, traffic aur weather feeds banata hai (kuch GPS lines jaanbujh kar kharab) | `data/raw/*.csv`, `riders.json`, `meta.json` |
| `etl` | I | GPS log padhta hai (context manager), pandas `merge_asof` se traffic/weather join karta hai | `data/processed/trip_features.csv`, `pings_clean.npy`, `etl_report.json` |
| `stats` | II | Patsy formula + statsmodels OLS, Breusch-Pagan test, robust standard errors | `reports/ols_summary.txt`, `ols_diagnostics.json`, `residual_spread_by_distance.csv` |
| `ml` | II | Ridge, RandomForest, HistGradientBoosting ka time-series cross-validation benchmark | `reports/model_benchmark.csv`, `holdout_predictions.csv` |
| `routing` | III, I | Dispatch simulation, Haversine matrix (broadcasting), 2-opt (`@guvectorize`), benchmarks | `reports/routing_results.csv`, `numpy_benchmarks.csv`, `route_sample.json` |
| `storage` | IV | HDF5 store, memmap, `@njit` grid index, speed benchmarks | `data/processed/pings.h5`, `reports/storage_benchmark.csv`, `grid_index_benchmark.csv` |
| `spark` | V | `.whl` package banata hai, PySpark job chalata hai (quality report, SLA report, geohash partitions) | `dist/sla_audit-0.1.0-py3-none-any.whl`, `reports/spark/*`, `data/processed/geohash_speed_profile.csv` |
| `dl` | V | PyTorch vs TensorFlow ETA network | `reports/dl_comparison.csv`, `figures/dl_learning_curves.png` |
| `viz` | IV | Saare graphs | `reports/figures/*.png` |
| `summary` | - | Sab ke headline numbers ek jagah | `reports/SUMMARY.md` |

**Sabse pehle `reports/SUMMARY.md` kholo.** Usme poore run ka saar milega.

---

## 5. Run ke baad kya check karna hai (checklist)

Ye sab files `reports/` me honi chahiye:

- [ ] `SUMMARY.md` (khulta hai aur tables dikhte hain)
- [ ] `model_benchmark.csv` (HistGradientBoosting ka MAE `mean_baseline` se bahut kam)
- [ ] `ols_summary.txt` aur `ols_diagnostics.json` (Breusch-Pagan p-value dikhta hai)
- [ ] `routing_results.csv` (`improvement_pct` positive, yaani 2-opt nearest-neighbour se behtar)
- [ ] `numpy_benchmarks.csv` (broadcasting loop se bahut tez, Numba Python se tez)
- [ ] `storage_benchmark.csv` aur `grid_index_benchmark.csv` (`results_match` = True)
- [ ] `spark/quality_report.json`, `spark/sla_report.csv`, `spark/catalyst_plan_*.txt`
- [ ] `dl_comparison.csv` (PyTorch aur TensorFlow dono ki rows)
- [ ] `figures/` me 5 se 6 PNG: `route_map_nn_vs_2opt.png`, `eta_error_panels.png`, `ols_heteroskedasticity.png`, `speed_heatmap.png`, `numpy_benchmarks.png`, `dl_learning_curves.png`

Tests bhi chalao:

```bash
pytest
```
Saare tests pass hone chahiye (ya kuch skip, agar koi library missing ho).

---

## 6. Folder map (kaunsi file kahan)

```
lastmile-eta/
├── run_all.py                  <- ek command me poora project
├── requirements.txt
├── README.md                   <- technical README (rubric mapping, architecture)
├── README_HOW_TO_RUN.md        <- ye guide
├── src/lastmile/
│   ├── models.py, exceptions.py, io_utils.py, fleet.py, etl.py   (Unit I)
│   ├── stats_models.py, ml_benchmark.py                          (Unit II)
│   ├── geo.py, vectorized.py, routing.py                         (Unit III)
│   ├── storage.py, grid_index.py, viz.py                         (Unit IV)
│   ├── dl/ (data, torch_model, keras_model, compare)             (Unit V)
│   └── simulator.py, config.py
├── spark_audit/                <- Spark package jo .whl banta hai
├── spark_jobs/run_spark_pipeline.py
├── tests/
├── data/       (generated data, GitHub par nahi jaata)
├── reports/    (results aur figures, GitHub par JAANA chahiye)
└── docs/SUBMISSION_GUIDE.md
```

---

## 7. Spark ko alag se manually chalana (optional)

`run_all.py` ye khud karta hai, par samajhne ke liye:

```bash
# 1) wheel banao
pip wheel ./spark_audit --no-deps -w dist

# 2) job chalao
python spark_jobs/run_spark_pipeline.py --wheel dist/sla_audit-0.1.0-py3-none-any.whl --cutoff-ts 1773000000

# Parquet writing band karna ho (Windows par problem aaye to):
python spark_jobs/run_spark_pipeline.py --wheel dist/sla_audit-0.1.0-py3-none-any.whl --no-parquet
```

`spark-submit` se bhi chal sakta hai:
```bash
spark-submit --py-files dist/sla_audit-0.1.0-py3-none-any.whl spark_jobs/run_spark_pipeline.py
```

---

## 8. Troubleshooting (error aaye to)

| Error / problem | Kya karein |
|---|---|
| `ModuleNotFoundError: No module named 'statsmodels'` (ya numba, h5py, ...) | Venv activate hai? `pip install -r requirements.txt` dobara chalao |
| `pip install numba` ya `tensorflow` fail ho raha hai | Python version check karo. 3.13 ho to Python **3.11 ya 3.12** se naya venv banao |
| Numba compile error / numpy version conflict | `pip install -U numba numpy`, na chale to Python 3.11 venv |
| `Java gateway process exited` / `JAVA_HOME is not set` | JDK 17 install karo, `java -version` check karo, `JAVA_HOME` set karo |
| Windows par Spark: `winutils` / `HADOOP_HOME` error | WSL ya Colab use karo. Ya job ko `--no-parquet` se chalao (Section 7) |
| `pip wheel` fail (internet nahi / build isolation) | `pip install setuptools wheel`, phir `pip wheel ./spark_audit --no-deps --no-build-isolation -w dist` |
| `MemoryError` ya laptop hang | `--scale small` use karo |
| `[dl] skipping tensorflow/keras` message | TensorFlow install nahi hua. Python 3.11/3.12 me install karo, phir `python run_all.py --stages dl viz summary` |
| Koi ek stage `FAILED` | Baaki stages chalte rehte hain. Error theek karke sirf wahi stage chalao: `python run_all.py --stages <naam>` |
| `FileNotFoundError: ... trip_features.csv` | Pehle `simulate` aur `etl` chalao (`python run_all.py --stages simulate etl`) |
| Results har baar alag? | Seed fixed hai (42), isliye data same banta hai. DL me thoda farak ho sakta hai |

**Pehli baar run par library-version ki chhoti errors aa sakti hain.** Statsmodels, Numba, HDF5, Spark aur DL wale hisse mere testing environment me install nahi ho paye the. Isliye agar koi stage fail ho to poora traceback copy karke bhej do, aur wahi fix ho jayega.

---

## 9. Google Colab par chalana (agar laptop weak hai ya Windows par Spark problem hai)

1. colab.research.google.com par naya notebook kholo.
2. Left side Files icon me `lastmile-eta.zip` upload karo.
3. Cells me chalao:
```python
!unzip -q lastmile-eta.zip
%cd lastmile-eta
!java -version
!pip install -q -r requirements.txt
!python run_all.py --scale small
```
4. Run ke baad `reports/` folder ko download karo (Files panel me folder ko zip karke: `!zip -r reports.zip reports`).

Colab me Java aam taur par pehle se hota hai. Colab ka runtime Python version alag ho sakta hai, to kisi library ka error aaye to bhej do.

---

## 10. GitHub par submit karna

Poora detail `docs/SUBMISSION_GUIDE.md` me hai. Short version:

1. github.com par **New repository** banao, naam `lastmile-eta`. README ya .gitignore tick **mat** karo.
2. Pehle `python run_all.py --scale full` (ya `small`) chala lo taaki `reports/` me tumhare apne results aa jayein.
3. Project folder me:
```bash
git init -b main
git add .
git commit -m "Last-mile ETA project"
git remote add origin https://github.com/<tumhara-username>/lastmile-eta.git
git push -u origin main
```
4. Push par password nahi chalta. Browser login, `gh auth login`, ya **Personal Access Token** (GitHub > Settings > Developer settings > Tokens) use karo.
5. Repo page kholo aur dekho: README dikh raha hai, `reports/` aur `reports/figures/` me files hain. `data/` me sirf `.gitkeep` honi chahiye (bada data ignore hota hai, ye theek hai).
6. Repo ka link copy karke class sheet ke **"Submission link"** column me apni row me paste karo. Repo **Public** rakho, ya Private rakhke sir ko collaborator banao.

---

## 11. Viva ke liye kya samajhna hai

Code ek baar padho, kam se kam ye cheezein explain kar paao:

| Unit | Samjhne wali baat |
|---|---|
| I | `CapacityExceededError` kab aur kyun raise hota hai. `OrderBatch.add` me kaunsi do limits check hoti hain. `PingReader` context manager kharab lines ke saath kya karta hai |
| I | `merge_asof` kya hai, aur "backward" direction aur 90 minute tolerance kyun |
| II | Patsy formula me spline (`bs`), interaction (`*`) aur `Treatment` vs `Sum` coding ka matlab |
| II | Heteroskedasticity kya hai, Breusch-Pagan kya test karta hai, HC3 aur log-model se kaise handle hota hai |
| II | Time-series cross-validation random split se behtar kyun hai (data leakage) |
| III | Haversine matrix broadcasting se kaise banta hai (`lat[:, None]` vs `lat[None, :]`) |
| III | 2-opt ka swap condition (`delta < 0`) aur `@guvectorize` ka layout `(n,n),(n)->(n)` |
| IV | Structured dtype aur HDF5 chunking/compression; grid index ka counting-sort (CSR) idea |
| V | Geohash partitioning kya hai; `.whl` package kaise banta hai aur Spark me kaise load hota hai; Catalyst plan me `Window` aur `Exchange` ka matlab |
| V | PyTorch aur Keras me same architecture, same split aur same seed kyun rakha |

---

## 12. Short commands cheat-sheet

```bash
# setup (ek baar)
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

Agar koi step me atak jao, error ka poora text copy karke bhej do.
