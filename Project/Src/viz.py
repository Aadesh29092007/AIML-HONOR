"""Unit IV - Matplotlib route maps / density maps and Seaborn ETA error distributions."""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from .config import PALETTE  # noqa: E402

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def _style():
    sns.set_theme(style="whitegrid", palette=PALETTE, rc={
        "axes.edgecolor": GRID, "grid.color": GRID, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.titleweight": "bold", "axes.titlesize": 11,
        "figure.dpi": 110, "savefig.dpi": 150, "lines.linewidth": 2, "font.size": 9})


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def route_maps(problems: list[dict], path: Path) -> Path:
    """Each problem: city, lat, lon (node 0 = hub), nn_tour, opt_tour, nn_km, opt_km."""
    _style()
    n = len(problems)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 5 * rows))
    for ax, pr in zip(np.ravel(axes), problems):
        lat, lon = pr["lat"], pr["lon"]
        for tour, color, ls, lab in ((pr["nn_tour"], PALETTE[1], "--", f"Nearest-neighbour  {pr['nn_km']:.1f} km"),
                                     (pr["opt_tour"], PALETTE[0], "-", f"2-opt (Numba)  {pr['opt_km']:.1f} km")):
            closed = np.append(tour, tour[0])
            ax.plot(lon[closed], lat[closed], ls, color=color, lw=1.6 if ls == "-" else 1.2,
                    alpha=0.95 if ls == "-" else 0.75, label=lab, zorder=2)
        ax.scatter(lon[1:], lat[1:], s=22, color="white", edgecolor=TEXT, linewidth=0.8, zorder=3, label="Drop")
        ax.scatter(lon[0], lat[0], s=140, marker="*", color=PALETTE[7], edgecolor="white", zorder=4, label="Hub")
        saving = 100 * (1 - pr["opt_km"] / pr["nn_km"])
        ax.set_title(f"{pr['city']} - {len(lat) - 1} drops, 2-opt saves {saving:.1f}%")
        ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
        ax.legend(loc="upper left", fontsize=7.5, frameon=True)
        ax.set_aspect(1 / np.cos(np.radians(lat.mean())))
    for ax in np.ravel(axes)[n:]:
        ax.axis("off")
    fig.suptitle("Route maps: multi-stop tours before and after batched 2-opt (Manhattan metric)", fontweight="bold")
    return _save(fig, path)


def density_maps(grids: dict[str, dict], path: Path) -> Path:
    """grids[city] = {'counts': (ny,nx), 'speed': (ny,nx), 'extent': [lon0,lon1,lat0,lat1], 'hubs': [(lat,lon)]}"""
    _style()
    fig, axes = plt.subplots(2, len(grids), figsize=(4.2 * len(grids), 7.5))
    for j, (city, g) in enumerate(grids.items()):
        ax = axes[0, j]
        im = ax.imshow(np.log10(g["counts"] + 1), origin="lower", extent=g["extent"], cmap="Blues", aspect="auto")
        for hl, ho in g["hubs"]:
            ax.scatter(ho, hl, marker="*", s=90, color=PALETTE[7], edgecolor="white", zorder=3)
        ax.set_title(f"{city}: GPS ping density")
        fig.colorbar(im, ax=ax, fraction=0.046, label="log10(pings + 1)")
        ax = axes[1, j]
        im = ax.imshow(g["speed"], origin="lower", extent=g["extent"], cmap="Blues_r", aspect="auto")
        ax.set_title(f"{city}: mean speed per cell")
        fig.colorbar(im, ax=ax, fraction=0.046, label="km/h")
        for a in axes[:, j]:
            a.set_xlabel("Longitude"); a.set_ylabel("Latitude"); a.grid(False)
            a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    fig.suptitle("Spatio-temporal grid index (@njit parallel): ping density and speed", fontweight="bold")
    return _save(fig, path)


def eta_error_distributions(pred: pd.DataFrame, models: list[str], path: Path) -> Path:
    """pred holds y_true, one column per model and context columns (weather, peak_period, distance_km)."""
    _style()
    long = (pred.melt(id_vars=["duration_min", "weather", "peak_period", "distance_km", "city"],
                      value_vars=models, var_name="model", value_name="pred")
            .assign(error=lambda d: d["pred"] - d["duration_min"], abs_error=lambda d: (d["pred"] - d["duration_min"]).abs()))
    pal = {m: PALETTE[i] for i, m in enumerate(models)}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    sns.kdeplot(data=long, x="error", hue="model", palette=pal, common_norm=False, fill=False,
                ax=axes[0, 0], clip=(-25, 25))
    axes[0, 0].axvline(0, color=MUTED, lw=1)
    axes[0, 0].set(title="ETA error density (pred - actual)", xlabel="Error (minutes)", xlim=(-20, 20))
    sns.boxplot(data=long, x="weather", y="abs_error", hue="model", palette=pal, showfliers=False,
                ax=axes[0, 1], linewidth=0.8, order=["clear", "cloudy", "fog", "rain", "heavy_rain"])
    axes[0, 1].set(title="Absolute error by weather", xlabel="", ylabel="|error| (minutes)")
    axes[0, 1].legend(fontsize=7, title="")
    best = models[0]
    sub = long[long.model == best]
    sns.violinplot(data=sub, x="peak_period", y="error", color=PALETTE[0], inner="quartile", cut=0, ax=axes[1, 0],
                   order=["night", "morning_peak", "midday", "evening_peak", "late"], linewidth=0.8)
    axes[1, 0].axhline(0, color=MUTED, lw=1)
    axes[1, 0].set(title=f"{best}: error by time-of-day period", xlabel="", ylabel="Error (minutes)", ylim=(-20, 20))
    ols = long[long.model == models[-1]] if "OLS" in models[-1] else sub
    axes[1, 1].hexbin(ols["distance_km"], ols["error"], gridsize=45, cmap="Blues", mincnt=1, bins="log")
    q = (ols.assign(bin=pd.cut(ols.distance_km, 12))
         .groupby("bin", observed=True).agg(d=("distance_km", "mean"), sd=("error", "std")))
    axes[1, 1].plot(q.d, q.sd, color=PALETTE[1], marker="o", ms=4, label="residual SD per distance bin")
    axes[1, 1].plot(q.d, -q.sd, color=PALETTE[1], marker="o", ms=4)
    axes[1, 1].set(title=f"{ols.model.iloc[0]}: residual spread grows with distance (heteroskedasticity)",
                   xlabel="Route distance to drop (km)", ylabel="Error (minutes)", ylim=(-25, 25))
    axes[1, 1].legend(fontsize=8)
    fig.suptitle("Seaborn ETA error distributions on the temporal hold-out set", fontweight="bold")
    return _save(fig, path)


def model_benchmark(table: pd.DataFrame, path: Path) -> Path:
    _style()
    t = table.sort_values("test_MAE")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(t) + 1.5))
    ax.barh(t["model"], t["test_MAE"], color=PALETTE[0], height=0.6)
    for y, v in enumerate(t["test_MAE"]):
        ax.text(v + 0.03, y, f"{v:.2f}", va="center", fontsize=8, color=TEXT)
    ax.invert_yaxis()
    ax.set(xlabel="Test MAE (minutes, lower is better)", title="ETA model benchmark (temporal hold-out)")
    return _save(fig, path)


def training_curves(hist: dict[str, pd.DataFrame], path: Path) -> Path:
    _style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, (name, h) in enumerate(hist.items()):
        axes[0].plot(h.epoch, h.train_loss, color=PALETTE[i], label=f"{name} train")
        axes[0].plot(h.epoch, h.val_loss, "--", color=PALETTE[i], label=f"{name} val")
        axes[1].plot(h.epoch, h.val_mae, color=PALETTE[i], marker="o", ms=3, label=name)
    axes[0].set(title="Huber loss", xlabel="Epoch", ylabel="Loss (scaled target)")
    axes[1].set(title="Validation MAE", xlabel="Epoch", ylabel="MAE (minutes)")
    for a in axes:
        a.legend(fontsize=8)
    fig.suptitle("Spatio-temporal ETA network: PyTorch vs TensorFlow/Keras", fontweight="bold")
    return _save(fig, path)


def speed_profiles(wide: pd.DataFrame, path: Path) -> Path:
    _style()
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, city in enumerate(wide.columns):
        ax.plot(wide.index, wide[city], color=PALETTE[i], label=city)
    ax.set(title="Median courier speed by hour (GPS pings joined with traffic/weather)",
           xlabel="Hour of day", ylabel="Median speed (km/h)", xticks=range(0, 24, 2))
    ax.legend(ncols=4, fontsize=8)
    return _save(fig, path)
