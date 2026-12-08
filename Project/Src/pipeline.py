"""End-to-end orchestrator: ``python run_pipeline.py [--quick] [--stages unit1,unit2,...]``.

Each stage persists its artefacts to ``data/`` and ``outputs/`` and its metrics to
``outputs/results.json`` so stages can be re-run independently.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .io_utils import load_json, read_feed, save_json, write_feed

log = logging.getLogger("lastmile")
RESULTS = C.OUT_DIR / "results.json"
RAW = C.DATA_DIR / "raw"
P = {
    "traffic": RAW / "traffic_feed.csv", "weather": RAW / "weather_feed.csv", "config": RAW / "sim_config.json",
    "pings": RAW / "gps_pings.parquet", "deliveries": RAW / "deliveries.parquet",
    "model_frame": C.DATA_DIR / "processed" / "model_frame.parquet",
    "pings_enriched": C.DATA_DIR / "processed" / "pings_enriched_sample.parquet",
    "h5": C.DATA_DIR / "gps_trajectories.h5", "memmap": C.DATA_DIR / "gps_pings.dat",
    "spark": C.DATA_DIR / "spark", "preds": C.TABLE_DIR / "test_predictions.parquet",
    "routes": C.DATA_DIR / "processed" / "route_problems.npz",
}
for _p in (RAW, C.DATA_DIR / "processed", C.DATA_DIR / "spark"):
    _p.mkdir(parents=True, exist_ok=True)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def _record(stage: str, payload: dict) -> None:
    res = load_json(RESULTS)
    res[stage] = _jsonable(payload)
    save_json(res, RESULTS)


def _hubs_table(cfg):
    from .simulator import FleetSimulator  # noqa: F401  (hubs are deterministic from config)
    rows = []
    for city in C.CITIES:
        for h in range(cfg.hubs_per_city):
            rows.append({"hub_id": f"{city[:3].upper()}-H{h}", "city": city, "n_riders": cfg.riders_per_hub})
    return pd.DataFrame(rows)


# ============================================================================ UNIT I
def unit1(cfg: C.SimConfig) -> dict:
    from . import wrangling as W
    from .entities import GeoPoint, Order, OrderBatch, RiderFactory
    from .exceptions import CapacityExceededError, DataFeedError, InvalidCoordinateError
    from .feeds import make_traffic_feed, make_weather_feed
    from .simulator import FleetSimulator

    t0 = time.perf_counter()
    cfg.to_json(P["config"])
    write_feed(make_traffic_feed(cfg), P["traffic"])
    write_feed(make_weather_feed(cfg), P["weather"])
    cfg = C.SimConfig.from_json(P["config"])                     # round-trip config through disk
    traffic = read_feed(P["traffic"], "traffic")
    weather = read_feed(P["weather"], "weather")

    # exception-handling demonstrations
    demo = {}
    bike = RiderFactory.create("bicycle", "DEMO-R0", "DEMO")
    batch = OrderBatch(bike, "DEMO-B1")
    try:
        for i in range(3):
            batch.add(Order(f"D{i}", "DEMO", "Nagpur", pd.Timestamp(cfg.start), GeoPoint(21.14, 79.08), 2, 1.0))
    except CapacityExceededError as e:
        demo["CapacityExceededError"] = str(e)
    try:
        GeoPoint(123.0, 79.0)
    except InvalidCoordinateError as e:
        demo["InvalidCoordinateError"] = str(e)
    try:
        read_feed(RAW / "missing_feed.csv", "traffic")
    except DataFeedError as e:
        demo["DataFeedError"] = str(e)
    try:
        RiderFactory.create("drone", "X", "Y")
    except ValueError as e:
        demo["FactoryValueError"] = str(e)

    sim = FleetSimulator(cfg, traffic, weather)
    deliveries, pings = sim.run()
    write_feed(deliveries, P["deliveries"])
    write_feed(pings, P["pings"])
    sim.fleet_summary().to_csv(C.TABLE_DIR / "fleet_summary.csv", index=False)

    t1 = time.perf_counter()
    enriched = W.enrich_pings(pings, traffic, weather, cfg)
    join_s = time.perf_counter() - t1
    coverage = {"traffic": float(enriched.congestion.notna().mean()), "weather": float(enriched.weather.notna().mean())}
    prof = W.speed_profile(enriched)
    prof["long"].to_csv(C.TABLE_DIR / "speed_profile_long.csv", index=False)
    prof["wide_hour_by_city"].to_csv(C.TABLE_DIR / "speed_hour_by_city_wide.csv")
    prof["city_by_weather"].to_csv(C.TABLE_DIR / "speed_city_by_weather.csv")
    enriched.sample(min(200_000, len(enriched)), random_state=0).to_parquet(P["pings_enriched"], index=False)

    hubs = _hubs_table(cfg)
    mf = W.build_model_frame(deliveries, traffic, weather, hubs, cfg)
    P["model_frame"].parent.mkdir(parents=True, exist_ok=True)
    mf.to_parquet(P["model_frame"], index=False)
    kpis = W.rider_kpis(mf, cfg.sla_minutes)
    kpis.to_csv(C.TABLE_DIR / "rider_type_kpis.csv", index=False)

    return {"n_orders": len(deliveries), "n_trips": int(deliveries.trip_id.nunique()), "n_gps_pings": len(pings),
            "n_hubs": len(sim.hubs), "n_riders": sum(len(h.riders) for h in sim.hubs),
            "capacity_splits": sum(h.capacity_splits for h in sim.hubs),
            "batch_size_dist": deliveries.batch_size.value_counts().sort_index().to_dict(),
            "mean_duration_min": float(deliveries.duration_min.mean()),
            "sla_breach_rate": float((deliveries.duration_min > cfg.sla_minutes).mean()),
            "join_seconds": join_s, "join_coverage": coverage, "model_frame_rows": len(mf),
            "exception_demos": demo, "speed_by_weather": prof["city_by_weather"].round(2).to_dict(),
            "seconds": time.perf_counter() - t0}


# ============================================================================ UNIT II
def unit2(cfg: C.SimConfig) -> dict:
    from . import modeling as M
    t0 = time.perf_counter()
    mf = pd.read_parquet(P["model_frame"])
    train, test = M.temporal_split(mf)
    pat = M.fit_patsy_models(train, test)
    res, X, y, Xt = pat["fitted"]["M2_spline_peak_interaction"]
    (C.TABLE_DIR / "ols_M2_summary.txt").write_text(str(res.summary()))
    het = M.heteroskedasticity_report(res, X, y, train, Xt, test)
    (C.TABLE_DIR / "wls_M2_summary.txt").write_text(str(het["_wls"].summary()))
    arima = M.arima_demand_diagnostics(mf)
    table, preds = M.benchmark_sklearn(train, test)
    extra = {"Patsy-OLS (M2)": res.predict(Xt).to_numpy(), "Patsy-WLS (M2)": het["_wls"].predict(Xt).to_numpy(),
             "Patsy-logOLS (M2)": M.log_model_predictions(train, test)}
    rows = []
    for name, p in extra.items():
        rows.append({"model": name, **{f"test_{k}": v for k, v in M._metrics(test.duration_min.to_numpy(), p).items()}})
    full_table = pd.concat([table, pd.DataFrame(rows)], ignore_index=True).sort_values("test_MAE")
    full_table.to_csv(C.TABLE_DIR / "model_benchmark_unit2.csv", index=False)
    pt = pd.DataFrame(pat["table"]).T
    pt.to_csv(C.TABLE_DIR / "patsy_formula_comparison.csv")
    pred = test[["order_id", "duration_min", "weather", "peak_period", "distance_km", "city"]].copy()
    for k, v in {**preds, **extra}.items():
        pred[k] = v
    pred.to_parquet(P["preds"], index=False)
    return {"n_train": len(train), "n_test": len(test), "split_date": str(test.date.min().date()),
            "formulas": M.FORMULAS, "patsy_table": pat["table"], "design_columns_M2": list(X.columns),
            "heteroskedasticity": het, "arima": arima,
            "benchmark": full_table.round(4).to_dict(orient="records"), "seconds": time.perf_counter() - t0}


# ============================================================================ UNIT III
def unit3(run: C.RunConfig) -> dict:
    from . import routing_numba as R
    from . import vectorized as V
    t0 = time.perf_counter()
    rng = np.random.default_rng(run.sim.seed)
    d = pd.read_parquet(P["deliveries"])
    out: dict = {}

    # ---- distance-matrix implementations on n=1000 points (equivalence + speed)
    sub = d.sample(1000, random_state=1)
    lat, lon = sub.drop_lat.to_numpy(), sub.drop_lon.to_numpy()
    timings, mats = {}, {}
    for name, fn in {"broadcast": lambda: V.haversine_matrix(lat, lon),
                     "ufunc.outer": lambda: V.haversine_outer(lat, lon),
                     "numba @vectorize": lambda: V.haversine_ufunc(lat[:, None], lon[:, None], lat[None, :], lon[None, :])}.items():
        fn()
        t = time.perf_counter(); mats[name] = fn(); timings[name] = (time.perf_counter() - t) * 1e3
    m = 120
    t = time.perf_counter()
    loop = np.array([[V.haversine_ufunc(lat[i], lon[i], lat[j], lon[j]) for j in range(m)] for i in range(m)])
    timings["python loop (extrapolated to n=1000)"] = (time.perf_counter() - t) * 1e3 * (1000 / m) ** 2
    out["distance_ms_n1000"] = timings
    out["distance_impls_agree"] = bool(np.allclose(mats["broadcast"], mats["ufunc.outer"]) and
                                       np.allclose(mats["broadcast"], mats["numba @vectorize"]) and
                                       np.allclose(loop, mats["broadcast"][:m, :m]))
    man = V.manhattan_matrix(lat, lon)
    out["manhattan_over_haversine_ratio"] = float(np.median(man[np.triu_indices(1000, 1)] /
                                                            mats["broadcast"][np.triu_indices(1000, 1)]))
    # multi-axis: every city at once -> (C, n, n); hubs x drops -> (C, H, N)
    cities = list(C.CITIES)
    per_city = [d[d.city == c].sample(400, random_state=2) for c in cities]
    lat_c = np.stack([x.drop_lat.to_numpy() for x in per_city])
    lon_c = np.stack([x.drop_lon.to_numpy() for x in per_city])
    Hc = V.haversine_matrix(lat_c, lon_c)
    hubs = d.groupby(["city", "hub_id"])[["hub_lat", "hub_lon"]].first().reset_index()
    hl = np.stack([hubs[hubs.city == c].hub_lat.to_numpy() for c in cities])
    ho = np.stack([hubs[hubs.city == c].hub_lon.to_numpy() for c in cities])
    cross = V.cross_haversine(hl, ho, lat_c, lon_c)
    out["batched_city_matrix_shape"] = Hc.shape
    out["hub_x_drop_tensor_shape"] = cross.shape
    out["batched_equals_per_city"] = bool(all(np.allclose(Hc[k], V.haversine_outer(lat_c[k], lon_c[k])) for k in range(len(cities))))
    out["nearest_hub_share"] = (np.bincount(cross.argmin(1).ravel(), minlength=cross.shape[1]) / cross.shape[0] / cross.shape[2]).round(3)

    # ---- strides & ufunc methods
    out["strides"] = V.stride_report(1500)
    rp = pd.read_parquet(P["pings"], columns=["rider_id", "trip_id", "ts", "speed_kmph"])
    one = rp[rp.trip_id == rp.trip_id.iloc[len(rp) // 2]].sort_values("ts")
    sp = one.speed_kmph.to_numpy(np.float64)
    rolled = V.rolling_speed(sp, 5)
    out["strided_rolling_equals_pandas"] = bool(np.allclose(rolled, pd.Series(sp).rolling(5).mean().dropna().to_numpy()))
    ts = one.ts.astype("int64").to_numpy().copy()
    jumbled = ts.copy(); jumbled[3] = jumbled[1]                 # inject a clock regression
    out["maximum_accumulate_monotone"] = bool(np.all(np.diff(V.monotone_clock(jumbled)) >= 0))

    # ---- batched 2-opt route optimisation
    B, n = run.n_route_problems, run.route_size
    plat, plon, meta = np.empty((B, n)), np.empty((B, n)), []
    hub_list = hubs.to_dict("records")
    for b in range(B):
        h = hub_list[b % len(hub_list)]
        drops = d[d.hub_id == h["hub_id"]].sample(n - 1, random_state=b)
        plat[b] = np.r_[h["hub_lat"], drops.drop_lat.to_numpy()]
        plon[b] = np.r_[h["hub_lon"], drops.drop_lon.to_numpy()]
        meta.append(h["city"])
    D = np.ascontiguousarray(V.manhattan_matrix(plat, plon))          # (B, n, n) by broadcasting
    nn = R.nearest_neighbour_gu(D)
    R.two_opt_gu(D[:2], nn[:2]); R.two_opt_gu_parallel(D[:2], nn[:2])  # JIT warm-up
    t = time.perf_counter(); opt = R.two_opt_gu(D, nn); t_cpu = time.perf_counter() - t
    t = time.perf_counter(); opt_par = R.two_opt_gu_parallel(D, nn); t_par = time.perf_counter() - t
    k = 8
    t = time.perf_counter(); ref = np.stack([R.two_opt_python(D[b], nn[b]) for b in range(k)]); t_py = time.perf_counter() - t
    rand = np.stack([np.r_[0, rng.permutation(np.arange(1, n))] for _ in range(B)])
    opt_from_rand = R.two_opt_gu(D, rand)
    L_nn, L_opt = V.tour_length(D, nn), V.tour_length(D, opt)
    # reduceat cross-check of tour lengths on the flattened segment array
    nxt = np.roll(opt, -1, axis=1)
    segs = D[np.arange(B)[:, None], opt, nxt].ravel()
    via_reduceat = V.route_lengths_reduceat(segs, np.arange(0, B * n, n))
    eta = V.cumulative_eta(segs[:n] / 18 * 60, np.full(n, 2.0))
    out["routing"] = {
        "B": B, "n": n, "valid_tours": bool(all(R.is_valid_tour(t_) for t_ in opt)),
        "gufunc_cpu_seconds": t_cpu, "gufunc_parallel_seconds": t_par,
        "python_seconds_extrapolated": t_py * B / k, "speedup_cpu_vs_python": t_py * B / k / t_cpu,
        "numba_equals_python": bool(np.array_equal(ref, opt[:k])), "parallel_equals_cpu": bool(np.array_equal(opt, opt_par)),
        "mean_km_random": float(V.tour_length(D, rand).mean()), "mean_km_nn": float(L_nn.mean()),
        "mean_km_2opt": float(L_opt.mean()), "mean_km_2opt_from_random": float(V.tour_length(D, opt_from_rand).mean()),
        "mean_saving_vs_nn_pct": float(100 * (1 - L_opt / L_nn).mean()),
        "reduceat_matches_tour_length": bool(np.allclose(via_reduceat, L_opt)),
        "eta_last_stop_min_example": float(eta[-1]),
    }
    # keep one problem per city for the route-map figure
    pick = [meta.index(c) for c in cities]
    np.savez(P["routes"], lat=plat[pick], lon=plon[pick], nn=nn[pick], opt=opt[pick],
             nn_km=L_nn[pick], opt_km=L_opt[pick], cities=np.array(cities))
    out["seconds"] = time.perf_counter() - t0
    return out


# ============================================================================ UNIT IV
def unit4(cfg: C.SimConfig) -> dict:
    from . import spatial_index as SI
    from . import storage as S
    from . import viz
    t0 = time.perf_counter()
    pings = pd.read_parquet(P["pings"])
    arr, riders = S.to_structured(pings)
    out: dict = {"dtype": str(arr.dtype.descr), "itemsize_bytes": arr.dtype.itemsize, "n": len(arr)}
    out["hdf5"] = S.write_hdf5(P["h5"], arr, riders)
    stats = S.chunked_city_stats(P["h5"])
    stats.to_csv(C.TABLE_DIR / "hdf5_chunked_city_stats.csv", index=False)
    t = time.perf_counter(); S.write_memmap(P["memmap"], arr); mm_w = time.perf_counter() - t
    t = time.perf_counter(); mm_stats = S.memmap_city_speed(P["memmap"], len(arr)); mm_r = time.perf_counter() - t
    merged = stats.merge(mm_stats, on="city", suffixes=("_h5", "_mm"))
    out["memmap"] = {"write_seconds": mm_w, "blocked_read_seconds": mm_r, "file_MB": P["memmap"].stat().st_size / 1e6,
                     "agrees_with_hdf5": bool(np.allclose(merged.mean_speed_h5, merged.mean_speed_mm, rtol=1e-5))}
    out["field_access_is_view"] = bool(np.shares_memory(arr, arr["lat"]))

    idx_res, grids = {}, {}
    rng = np.random.default_rng(cfg.seed)
    hubs = pd.read_parquet(P["deliveries"], columns=["city", "hub_lat", "hub_lon"]).drop_duplicates()
    for city in C.CITIES:
        a = S.read_city(P["h5"], city)
        spec = SI.GridSpec(a["lat"].min(), a["lat"].max(), a["lon"].min(), a["lon"].max(), a["ts"].min(), a["ts"].max())
        SI.build_index(a[:1000], spec)                                   # JIT warm-up
        t = time.perf_counter(); cells, cs, order = SI.build_index(a, spec); t_build = time.perf_counter() - t
        S.write_index(P["h5"], city, cs, order, spec.meta())
        lat_, lon_, ts_ = a["lat"], a["lon"], a["ts"]
        SI.query_box(lat_, lon_, ts_, cs, order, lat_[0], lat_[0], lon_[0], lon_[0], ts_[0], ts_[0], *spec.as_tuple())
        tq = tb = 0.0; ok = True; hits = 0
        for _ in range(200):
            i = rng.integers(len(a))
            q = (lat_[i] - 0.006, lat_[i] + 0.006, lon_[i] - 0.006, lon_[i] + 0.006,
                 ts_[i] - 1800 * 10 ** 9, ts_[i] + 1800 * 10 ** 9)
            t = time.perf_counter(); r1 = SI.query_box(lat_, lon_, ts_, cs, order, *q, *spec.as_tuple()); tq += time.perf_counter() - t
            t = time.perf_counter(); r2 = SI.brute_force_query(a, *q); tb += time.perf_counter() - t
            ok &= np.array_equal(r1, r2); hits += len(r1)
        idx_res[city] = {"n_pings": len(a), "cells": spec.ncells, "build_ms": t_build * 1e3,
                         "index_query_ms_avg": tq / 200 * 1e3, "brute_force_ms_avg": tb / 200 * 1e3,
                         "speedup": tb / tq, "results_identical": bool(ok), "avg_hits": hits / 200}
        spatial = cells % (spec.nx * spec.ny)
        counts = np.bincount(spatial, minlength=spec.nx * spec.ny).reshape(spec.ny, spec.nx)
        speed = SI.cell_mean_speed(spatial, a["speed_kmph"].astype(np.float64), spec.nx * spec.ny).reshape(spec.ny, spec.nx)
        hc = hubs[hubs.city == city]
        grids[city] = {"counts": counts, "speed": speed, "hubs": list(zip(hc.hub_lat, hc.hub_lon)),
                       "extent": [spec.lon_min, spec.lon_min + spec.nx * spec.dlon, spec.lat_min, spec.lat_min + spec.ny * spec.dlat]}
    out["grid_index"] = idx_res

    r = np.load(P["routes"])
    problems = [{"city": str(r["cities"][i]), "lat": r["lat"][i], "lon": r["lon"][i], "nn_tour": r["nn"][i],
                 "opt_tour": r["opt"][i], "nn_km": float(r["nn_km"][i]), "opt_km": float(r["opt_km"][i])}
                for i in range(len(r["cities"]))]
    viz.route_maps(problems, C.FIG_DIR / "route_maps_2opt.png")
    viz.density_maps(grids, C.FIG_DIR / "gps_density_speed_grid.png")
    viz.speed_profiles(pd.read_csv(C.TABLE_DIR / "speed_hour_by_city_wide.csv", index_col=0), C.FIG_DIR / "speed_profile_by_hour.png")
    out["seconds"] = time.perf_counter() - t0
    return out


# ============================================================================ UNIT V
def ensure_wheel() -> Path:
    pkg = C.ROOT / "packages" / "sla_audit"
    subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation", str(pkg)], check=True,
                   capture_output=True)
    wheel = sorted((pkg / "dist").glob("sla_audit-*.whl"))[-1]
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--force-reinstall", "--no-deps",
                    "--break-system-packages", str(wheel)], check=True, capture_output=True)
    importlib.invalidate_caches()
    return wheel


def unit5_spark(run: C.RunConfig) -> dict:
    from .spark_pipeline import run_spark_stage
    t0 = time.perf_counter()
    wheel = ensure_wheel()
    res = run_spark_stage(P["pings"], P["deliveries"], P["spark"], wheel, run.sim.sla_minutes,
                          run.spark_partitions, run.spark_replicate)
    res["seconds"] = time.perf_counter() - t0
    return res


def unit5_dl(run: C.RunConfig) -> dict:
    from . import dl_data
    from . import modeling as M
    cfg = run.sim
    t0 = time.perf_counter()
    mf = pd.read_parquet(P["model_frame"])
    train, test = M.temporal_split(mf)
    traffic = read_feed(P["traffic"], "traffic")
    speed = pd.read_parquet(P["spark"] / "geohash5_speed_15min.parquet")
    tr, va, te, prep, test_df = dl_data.build(train, test, traffic, speed, cfg)
    out = {"n_train": len(tr), "n_val": len(va), "n_test": len(te), "seq_shape": list(tr.seq.shape[1:]),
           "n_numeric": tr.num.shape[1], "embeddings": dict(zip(dl_data.CAT_COLS, prep.cardinalities))}
    import torch
    from . import eta_torch
    tm, th, tinfo = eta_torch.train_torch(tr, va, prep, epochs=run.dl_epochs, bs=run.dl_batch, seed=cfg.seed)
    p_torch = eta_torch.predict(tm, te, prep)
    torch.save(tm.state_dict(), C.MODEL_DIR / "eta_pytorch.pt")
    from . import eta_tf
    km, kh, kinfo = eta_tf.train_tf(tr, va, prep, epochs=run.dl_epochs, bs=run.dl_batch, seed=cfg.seed)
    p_tf = eta_tf.predict(km, te, prep)
    km.save(C.MODEL_DIR / "eta_tensorflow.keras")
    y = test_df.duration_min.to_numpy()
    out["pytorch"] = {**tinfo, **{f"test_{k}": v for k, v in M._metrics(y, p_torch).items()}}
    out["tensorflow"] = {**kinfo, **{f"test_{k}": v for k, v in M._metrics(y, p_tf).items()}}
    out["frameworks_prediction_corr"] = float(np.corrcoef(p_torch, p_tf)[0, 1])
    th.assign(framework="PyTorch").to_csv(C.TABLE_DIR / "dl_history_pytorch.csv", index=False)
    kh.assign(framework="TensorFlow").to_csv(C.TABLE_DIR / "dl_history_tensorflow.csv", index=False)
    preds = pd.read_parquet(P["preds"]).set_index("order_id")
    preds.loc[test_df.order_id.to_numpy(), "PyTorch ST-GRU"] = p_torch
    preds.loc[test_df.order_id.to_numpy(), "TensorFlow ST-GRU"] = p_tf
    preds.reset_index().to_parquet(P["preds"], index=False)
    from . import viz
    viz.training_curves({"PyTorch": th, "TensorFlow": kh}, C.FIG_DIR / "dl_training_curves.png")
    out["seconds"] = time.perf_counter() - t0
    return out


# ============================================================================ final figures + report
def figures_and_report() -> dict:
    from . import modeling as M
    from . import viz
    from .report import write_report
    preds = pd.read_parquet(P["preds"])
    model_cols = [c for c in preds.columns if c not in {"order_id", "duration_min", "weather", "peak_period", "distance_km", "city"}]
    rows = [{"model": m, **{f"test_{k}": v for k, v in M._metrics(preds.duration_min.to_numpy(), preds[m].to_numpy()).items()}}
            for m in model_cols]
    table = pd.DataFrame(rows).sort_values("test_MAE").reset_index(drop=True)
    table.to_csv(C.TABLE_DIR / "final_model_leaderboard.csv", index=False)
    viz.model_benchmark(table, C.FIG_DIR / "model_benchmark_mae.png")
    best = table.model.iloc[0]
    chosen = [best] + [m for m in ("PyTorch ST-GRU", "TensorFlow ST-GRU", "Patsy-OLS (M2)") if m in model_cols and m != best]
    viz.eta_error_distributions(preds, chosen, C.FIG_DIR / "eta_error_distributions.png")
    res = {"leaderboard": table.round(4).to_dict(orient="records"), "best_model": best}
    _record("final", res)
    write_report(load_json(RESULTS), C.ROOT / "REPORT.md")
    return res


STAGES = ["unit1", "unit2", "unit3", "unit4", "unit5_spark", "unit5_dl", "report"]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Assignment 18 - last-mile routing & ETA pipeline")
    ap.add_argument("--quick", action="store_true", help="small smoke-test configuration")
    ap.add_argument("--stages", default="all", help=f"comma list from {STAGES} or 'all'")
    ap.add_argument("--replicate", type=int, default=1, help="multiply GPS events inside Spark")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    warnings.filterwarnings("ignore")
    run = C.RunConfig(sim=C.SimConfig.quick() if args.quick else C.SimConfig(), spark_replicate=args.replicate)
    if args.quick:
        run.dl_epochs, run.n_route_problems = 6, 64
    stages = STAGES if args.stages == "all" else args.stages.split(",")
    if "unit1" in stages and RESULTS.exists():
        RESULTS.unlink()
    runners = {"unit1": lambda: unit1(run.sim), "unit2": lambda: unit2(run.sim), "unit3": lambda: unit3(run),
               "unit4": lambda: unit4(run.sim), "unit5_spark": lambda: unit5_spark(run),
               "unit5_dl": lambda: unit5_dl(run), "report": figures_and_report}
    for s in stages:
        log.info("===== %s =====", s)
        t = time.perf_counter()
        res = runners[s]()
        if s != "report":
            _record(s, res)
        log.info("%s finished in %.1fs", s, time.perf_counter() - t)
    log.info("results -> %s", RESULTS)


if __name__ == "__main__":
    main()
