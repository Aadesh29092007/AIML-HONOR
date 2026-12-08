"""Unit V - shared tensors for the spatio-temporal ETA networks (framework-agnostic NumPy).

Inputs per delivery
* ``seq``  (T=8, C=2): the last two hours (8 x 15 min) of the drop location's
           traffic congestion (feed) and Spark-derived median GPS speed of its geohash-5 cell
* ``num``  standardised numeric features (distance, items, queue wait, cyclic time ...)
* ``cat``  integer codes for embeddings (city, rider type, weather, period, hub, drop zone)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from sla_audit.geohash import encode

from .config import CITIES, SimConfig

SEQ_LEN = 8
NUM_COLS = ["distance_km", "direct_km", "n_items", "weight_kg", "batch_size", "batch_position", "queue_wait_min",
            "wave_size", "temp_c", "precip_mm", "congestion", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
CAT_COLS = ["city", "rider_type", "weather", "peak_period", "hub_id", "zone_key"]


@dataclass
class ETATensors:
    seq: np.ndarray
    num: np.ndarray
    cat: np.ndarray
    y: np.ndarray

    def __len__(self):
        return len(self.y)

    def subset(self, idx):
        return ETATensors(self.seq[idx], self.num[idx], self.cat[idx], self.y[idx])


@dataclass
class ETAPrep:
    num_mean: np.ndarray
    num_std: np.ndarray
    seq_mean: np.ndarray
    seq_std: np.ndarray
    y_mean: float
    y_std: float
    vocab: dict[str, dict]

    @property
    def cardinalities(self) -> list[int]:
        return [len(self.vocab[c]) + 1 for c in CAT_COLS]      # +1 for unknown


def _sequences(df: pd.DataFrame, traffic: pd.DataFrame, speed: pd.DataFrame, cfg: SimConfig) -> np.ndarray:
    t0 = pd.Timestamp(cfg.start)
    n15 = cfg.n_days * 96
    g2 = cfg.zone_grid ** 2
    # traffic cube [city, zone, t]
    cities = list(CITIES)
    cube = np.zeros((len(cities), g2, n15), dtype=np.float32)
    tr = traffic.assign(t=((traffic.ts - t0) // pd.Timedelta("15min")).astype(int))
    tr = tr[(tr.t >= 0) & (tr.t < n15)]
    cube[tr.city.map({c: i for i, c in enumerate(cities)}).to_numpy(), tr.zone.to_numpy(), tr.t.to_numpy()] = tr.congestion
    # spark speed matrix [(city,gh5), t] with forward/back fill then city fallback
    sp = speed.assign(t=((pd.to_datetime(speed.bucket) - t0) // pd.Timedelta("15min")).astype(int))
    sp = sp[(sp.t >= 0) & (sp.t < n15)]
    keys = {k: i for i, k in enumerate(sorted(set(zip(sp.city, sp.gh5))))}
    S = np.full((len(keys) + 1, n15), np.nan, dtype=np.float32)
    S[[keys[k] for k in zip(sp.city, sp.gh5)], sp.t.to_numpy()] = sp.median_speed
    S = pd.DataFrame(S.T).ffill().bfill().T.to_numpy().astype(np.float32, copy=True)
    S[np.isnan(S)] = np.nanmean(S)
    S[-1] = np.nanmean(S[:-1], axis=0)                           # unknown cell -> network mean
    bucket = ((df.dispatched_at - t0) // pd.Timedelta("15min")).astype(int).to_numpy()
    lags = np.clip(bucket[:, None] - np.arange(SEQ_LEN, 0, -1)[None, :], 0, n15 - 1)   # strictly before dispatch
    ci = df.city.map({c: i for i, c in enumerate(cities)}).to_numpy()
    traffic_seq = cube[ci[:, None], df.zone.to_numpy()[:, None], lags]
    ki = np.array([keys.get(k, len(keys)) for k in zip(df.city, df.drop_gh5)])
    speed_seq = S[ki[:, None], lags]
    return np.stack([traffic_seq, speed_seq], axis=-1).astype(np.float32)


def add_features(df: pd.DataFrame, cfg: SimConfig) -> pd.DataFrame:
    frac = (df.dispatched_at.dt.hour + df.dispatched_at.dt.minute / 60) / 24
    return df.assign(
        hour_sin=np.sin(2 * np.pi * frac), hour_cos=np.cos(2 * np.pi * frac),
        dow_sin=np.sin(2 * np.pi * df.dow / 7), dow_cos=np.cos(2 * np.pi * df.dow / 7),
        zone_key=df.city + "_" + df.zone.astype(str),
        drop_gh5=[encode(a, b, 5) for a, b in zip(df.drop_lat, df.drop_lon)])


def fit_prep(train: pd.DataFrame, seq_train: np.ndarray) -> ETAPrep:
    num = train[NUM_COLS].to_numpy(np.float32)
    vocab = {c: {v: i + 1 for i, v in enumerate(sorted(train[c].astype(str).unique()))} for c in CAT_COLS}
    return ETAPrep(num.mean(0), num.std(0) + 1e-6, seq_train.reshape(-1, seq_train.shape[-1]).mean(0),
                   seq_train.reshape(-1, seq_train.shape[-1]).std(0) + 1e-6,
                   float(train.duration_min.mean()), float(train.duration_min.std()), vocab)


def transform(df: pd.DataFrame, seq: np.ndarray, prep: ETAPrep) -> ETATensors:
    num = (df[NUM_COLS].to_numpy(np.float32) - prep.num_mean) / prep.num_std
    cat = np.stack([df[c].astype(str).map(prep.vocab[c]).fillna(0).to_numpy(np.int64) for c in CAT_COLS], axis=1)
    s = (seq - prep.seq_mean) / prep.seq_std
    y = ((df.duration_min.to_numpy(np.float32) - prep.y_mean) / prep.y_std).astype(np.float32)
    return ETATensors(s.astype(np.float32), num.astype(np.float32), cat, y)


def build(train: pd.DataFrame, test: pd.DataFrame, traffic, speed, cfg: SimConfig, val_frac: float = 0.15):
    train, test = add_features(train, cfg), add_features(test, cfg)
    seq_tr, seq_te = _sequences(train, traffic, speed, cfg), _sequences(test, traffic, speed, cfg)
    prep = fit_prep(train, seq_tr)
    tr = transform(train, seq_tr, prep)
    te = transform(test, seq_te, prep)
    order = np.argsort(train.dispatched_at.to_numpy(), kind="stable")    # chronological validation tail
    cut = int(len(order) * (1 - val_frac))
    return tr.subset(order[:cut]), tr.subset(order[cut:]), te, prep, test
