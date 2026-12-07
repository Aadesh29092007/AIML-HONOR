#!/usr/bin/env python
"""Run the whole last-mile project end to end:  python run_all.py --scale small

Stages (in order): simulate, etl, stats, ml, routing, storage, spark, dl, viz, summary.
Pick some with --stages, drop some with --skip.  A failing stage is reported and the run continues.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lastmile import config as C  # noqa: E402
from lastmile.io_utils import load_json, save_json  # noqa: E402

STAGES = ["simulate", "etl", "stats", "ml", "routing", "storage", "spark", "dl", "viz", "summary"]
FEATURES = C.PROC_DIR / "trip_features.csv"


# ----------------------------------------------------------------------------- stages
def stage_simulate(args):
    from lastmile.simulator import generate_dataset
    generate_dataset(C.SCALES[args.scale], C.RAW_DIR)


def stage_etl(args):
    from lastmile.etl import run_etl
    run_etl(C.RAW_DIR, C.PROC_DIR)


def stage_stats(args):
    from lastmile import stats_models as sm
    out = sm.run_stats(pd.read_csv(FEATURES))
    C.REPORTS_DIR.mkdir(exist_ok=True)
    (C.REPORTS_DIR / "ols_summary.txt").write_text(out["summary_text"])
    save_json({k: out[k] for k in ("r2", "r2_adj", "n_obs", "bp_raw", "bp_log_model", "design_columns")},
              C.REPORTS_DIR / "ols_diagnostics.json")
    out["spread_by_distance"].to_csv(C.REPORTS_DIR / "residual_spread_by_distance.csv", index=False)
    out["se_comparison"].to_csv(C.REPORTS_DIR / "ols_se_classic_vs_hc3.csv", index_label="term")
    out["weather_contrasts"].to_csv(C.REPORTS_DIR / "weather_contrasts.csv", index=False)
    out["residuals"].to_csv(C.REPORTS_DIR / "ols_residuals.csv", index=False)
    print(f"[stats] R2={out['r2']:.3f}  Breusch-Pagan p={out['bp_raw']['lm_pvalue']:.3g} "
          f"(log-model p={out['bp_log_model']['lm_pvalue']:.3g})")


def stage_ml(args):
    from lastmile.ml_benchmark import benchmark_regressors
    table, preds = benchmark_regressors(pd.read_csv(FEATURES))
    table.to_csv(C.REPORTS_DIR / "model_benchmark.csv", index=False)
    preds.to_csv(C.REPORTS_DIR / "holdout_predictions.csv", index=False)
    print(table.to_string(index=False))


def _timeit(fn, repeat=3):
    best = np.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def stage_routing(args):
    from lastmile import geo, vectorized
    from lastmile.fleet import batches_to_frame, build_fleet, simulate_dispatch
    from lastmile.routing import evaluate_batches, optimise_routes, two_opt_python

    trips = pd.read_csv(C.RAW_DIR / "trips.csv")
    fleet = build_fleet(pd.read_csv(C.RAW_DIR / "hubs.csv"), load_json(C.RAW_DIR / "riders.json"))
    results, stats = simulate_dispatch(trips, fleet, window_s=900)
    batches = batches_to_frame(results)
    batches.to_csv(C.REPORTS_DIR / "dispatch_batches.csv", index=False)
    print(f"[routing] dispatch stats: {dict(stats)}")

    coords = [b.coords(hub) for hub, b in results if len(b) >= 2]
    table, sample = evaluate_batches(coords)
    table.to_csv(C.REPORTS_DIR / "routing_results.csv", index=False)
    save_json(sample, C.REPORTS_DIR / "route_sample.json")
    big = table[table["n_nodes"] >= 5]
    print(f"[routing] {len(table)} multi-stop batches; mean 2-opt gain over nearest-neighbour "
          f"{table['improvement_pct'].mean():.2f}% (batches with >=4 stops: {big['improvement_pct'].mean():.2f}%)")

    # ---- NumPy / Numba benchmarks -----------------------------------------------------
    rng = np.random.default_rng(0)
    lat, lon = 19 + rng.random(120) * 0.1, 72.8 + rng.random(120) * 0.1
    B, n = 400, 10
    blat, blon = 19 + rng.random((B, n)) * 0.1, 72.8 + rng.random((B, n)) * 0.1
    D = geo.haversine_matrix(blat, blon)
    nn = np.stack([geo.nearest_neighbour_tour(D[k]) for k in range(B)])
    optimise_routes(D[:2], nn[:2])                                   # warm-up (compile) before timing
    bench = [
        {"task": "haversine 120x120: double loop", "seconds": _timeit(lambda: geo.haversine_matrix_loop(lat, lon), 1)},
        {"task": "haversine 120x120: broadcasting", "seconds": _timeit(lambda: geo.haversine_matrix(lat, lon))},
        {"task": f"2-opt {B} routes: pure Python", "seconds": _timeit(lambda: [two_opt_python(D[k], nn[k]) for k in range(B)], 1)},
        {"task": f"2-opt {B} routes: Numba loop of single calls", "seconds": _timeit(lambda: [optimise_routes(D[k:k + 1], nn[k:k + 1]) for k in range(B)])},
        {"task": f"2-opt {B} routes: Numba @guvectorize batch", "seconds": _timeit(lambda: optimise_routes(D, nn))},
    ]
    pd.DataFrame(bench).round(6).to_csv(C.REPORTS_DIR / "numpy_benchmarks.csv", index=False)

    checks = {"memory_order": vectorized.memory_order_benchmark(2000, 3)}
    pings_file = C.PROC_DIR / "pings_clean.npy"
    if pings_file.exists():
        pings = np.load(pings_file, mmap_mode="r")
        ids, km = vectorized.per_trip_path_km(np.asarray(pings["trip_id"]), np.asarray(pings["lat"]), np.asarray(pings["lon"]))
        straight = trips.set_index("order_id")["distance_km"].reindex(ids).to_numpy()
        checks["gps_path_vs_straight_line_median_ratio"] = float(np.nanmedian(km / straight))
        checks["trips_with_path"] = int(len(ids))
    save_json(checks, C.REPORTS_DIR / "numpy_checks.json")
    print(pd.DataFrame(bench).round(5).to_string(index=False))


def stage_storage(args):
    from lastmile import storage
    from lastmile.config import CITY_NAMES
    from lastmile.grid_index import SpatioTemporalGrid, benchmark_grid_vs_scan

    pings = np.load(C.PROC_DIR / "pings_clean.npy")
    h5 = C.PROC_DIR / "pings.h5"
    info = storage.write_hdf5(h5, pings)
    tree = storage.hdf5_tree(h5)
    print(f"[storage] HDF5: {info['datasets']} datasets, {info['bytes'] / 2**20:.1f} MB (raw array {pings.nbytes / 2**20:.1f} MB)")
    for ci, city in enumerate(CITY_NAMES):                           # round-trip check for every city
        back = storage.read_hdf5(h5, city)
        orig = pings[pings["city_code"] == ci]
        same = np.array_equal(np.sort(back, order=["ts", "trip_id"]), np.sort(orig, order=["ts", "trip_id"]))
        assert same, f"HDF5 round-trip mismatch for {city}"
    pd.DataFrame(tree, columns=["dataset", "rows"]).to_csv(C.REPORTS_DIR / "hdf5_tree.csv", index=False)

    work = C.PROC_DIR / "storage_bench"
    storage.benchmark_storage(pings, work).to_csv(C.REPORTS_DIR / "storage_benchmark.csv", index=False)
    shutil.rmtree(work, ignore_errors=True)

    rows = []
    for ci, city in enumerate(CITY_NAMES):
        m = pings["city_code"] == ci
        grid = SpatioTemporalGrid(city, pings["lat"][m], pings["lon"][m], pings["ts"][m])
        rows.append({"city": city, **benchmark_grid_vs_scan(grid, n_queries=300)})
    grid_table = pd.DataFrame(rows).round(6)
    grid_table.to_csv(C.REPORTS_DIR / "grid_index_benchmark.csv", index=False)
    print(grid_table.to_string(index=False))


def _wheel_path() -> Path:
    wheels = sorted(C.DIST_DIR.glob("sla_audit-*.whl"))
    if not wheels:
        raise FileNotFoundError("wheel build produced nothing in dist/")
    return wheels[-1]


def stage_spark(args):
    from lastmile.dl.data import train_cutoff_ts

    C.DIST_DIR.mkdir(exist_ok=True)
    for old in C.DIST_DIR.glob("sla_audit-*.whl"):
        old.unlink()
    subprocess.run([sys.executable, "-m", "pip", "wheel", str(ROOT / "spark_audit"), "--no-deps", "-w", str(C.DIST_DIR)], check=True)
    wheel = _wheel_path()
    print(f"[spark] built {wheel.name}")
    cutoff = train_cutoff_ts(FEATURES)
    subprocess.run([sys.executable, str(ROOT / "spark_jobs" / "run_spark_pipeline.py"), "--wheel", str(wheel),
                    "--cutoff-ts", str(cutoff), "--sla-minutes", str(C.SLA_MINUTES),
                    "--precision", str(C.GEOHASH_PRECISION)], check=True)


def stage_dl(args):
    from lastmile.dl.compare import run_comparison
    table = run_comparison(FEATURES, C.PROC_DIR / "geohash_speed_profile.csv", C.REPORTS_DIR, epochs=args.epochs)
    print(table.to_string(index=False))


def stage_viz(args):
    from lastmile import viz
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    R, F = C.REPORTS_DIR, C.FIG_DIR
    made = []
    if (R / "holdout_predictions.csv").exists():
        made.append(viz.plot_eta_errors(pd.read_csv(R / "holdout_predictions.csv"), F / "eta_error_panels.png"))
    if (R / "route_sample.json").exists():
        sample = load_json(R / "route_sample.json")
        if sample:
            made.append(viz.plot_route_map(sample, F / "route_map_nn_vs_2opt.png"))
    if (R / "ols_residuals.csv").exists():
        made.append(viz.plot_heteroskedasticity(pd.read_csv(R / "ols_residuals.csv"), F / "ols_heteroskedasticity.png"))
    if (C.PROC_DIR / "speed_by_hour_city.csv").exists():
        made.append(viz.plot_speed_heatmap(pd.read_csv(C.PROC_DIR / "speed_by_hour_city.csv", index_col=0), F / "speed_heatmap.png"))
    if (R / "numpy_benchmarks.csv").exists():
        made.append(viz.plot_benchmark_bars(pd.read_csv(R / "numpy_benchmarks.csv"), "task", "seconds",
                                            "NumPy / Numba benchmarks (log scale)", F / "numpy_benchmarks.png"))
    print("[viz] wrote:", ", ".join(p.name for p in made))


def _md(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)) + "\n"


def stage_summary(args):
    R = C.REPORTS_DIR
    parts = ["# Run summary\n", f"_scale: `{args.scale}`_\n"]
    sections = [("Dataset / ETL", C.PROC_DIR / "etl_report.json"), ("OLS diagnostics", R / "ols_diagnostics.json"),
                ("NumPy checks", R / "numpy_checks.json"), ("Spark summary", R / "spark" / "spark_summary.json")]
    for title, path in sections:
        if path.exists():
            data = load_json(path)
            data.pop("design_columns", None)
            parts.append(f"## {title}\n```json\n{json.dumps(data, indent=2)}\n```\n")
    for title, name in [("scikit-learn benchmark", "model_benchmark.csv"), ("Residual spread by distance", "residual_spread_by_distance.csv"),
                        ("Routing: 2-opt vs nearest-neighbour (first rows)", "routing_results.csv"), ("NumPy / Numba timings", "numpy_benchmarks.csv"),
                        ("Storage formats", "storage_benchmark.csv"), ("Spatio-temporal grid index", "grid_index_benchmark.csv"),
                        ("PyTorch vs TensorFlow", "dl_comparison.csv"), ("SLA breaches by geohash (top 10)", "spark/sla_report.csv")]:
        p = R / name
        if p.exists():
            parts.append(f"## {title}\n{_md(pd.read_csv(p).head(10))}")
    (R / "SUMMARY.md").write_text("\n".join(parts))
    print(f"[summary] wrote {R / 'SUMMARY.md'}")


# ----------------------------------------------------------------------------- driver
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale", choices=list(C.SCALES), default="small",
                    help="tiny (seconds) | small (~0.4M pings) | full (~2.8M pings, the 'millions of events' run)")
    ap.add_argument("--stages", nargs="+", choices=STAGES, default=STAGES)
    ap.add_argument("--skip", nargs="*", choices=STAGES, default=[])
    ap.add_argument("--epochs", type=int, default=40, help="max epochs for the deep-learning stage")
    args = ap.parse_args()

    for d in (C.RAW_DIR, C.PROC_DIR, C.REPORTS_DIR, C.FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    status = {}
    for name in [s for s in STAGES if s in args.stages and s not in args.skip]:
        print(f"\n=== {name} " + "=" * (60 - len(name)))
        t0 = time.perf_counter()
        try:
            globals()[f"stage_{name}"](args)
            status[name] = ("ok", time.perf_counter() - t0)
        except Exception:
            traceback.print_exc()
            status[name] = ("FAILED", time.perf_counter() - t0)
    print("\n=== status " + "=" * 52)
    for name, (st, secs) in status.items():
        print(f"{name:<10} {st:<7} {secs:7.1f}s")
    return 0 if all(s == "ok" for s, _ in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
