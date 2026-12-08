"""Unit V - PyTorch spatio-temporal ETA network (GRU over traffic/speed history + embeddings + MLP)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .dl_data import CAT_COLS, ETAPrep, ETATensors

EMB_DIMS = {"city": 3, "rider_type": 3, "weather": 3, "peak_period": 3, "hub_id": 4, "zone_key": 8}


class SpatioTemporalETANet(nn.Module):
    def __init__(self, n_num: int, n_seq_ch: int, cardinalities: list[int], hidden: int = 32):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(card, EMB_DIMS[c]) for c, card in zip(CAT_COLS, cardinalities)])
        self.gru = nn.GRU(n_seq_ch, hidden, batch_first=True)
        d_in = hidden + n_num + sum(EMB_DIMS.values())
        self.head = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(0.1),
                                  nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, seq, num, cat):
        _, h = self.gru(seq)                                   # h: (1, B, hidden) - temporal summary
        emb = [e(cat[:, i]) for i, e in enumerate(self.embs)]   # spatial/context embeddings
        return self.head(torch.cat([h[-1], num, *emb], dim=1)).squeeze(1)


def _loader(t: ETATensors, bs: int, shuffle: bool):
    ds = TensorDataset(torch.from_numpy(t.seq), torch.from_numpy(t.num), torch.from_numpy(t.cat), torch.from_numpy(t.y))
    return DataLoader(ds, batch_size=bs, shuffle=shuffle)


def predict(model, t: ETATensors, prep: ETAPrep, bs: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for s, n, c, _ in _loader(t, bs, False):
            out.append(model(s, n, c).numpy())
    return np.concatenate(out) * prep.y_std + prep.y_mean


def train_torch(tr: ETATensors, va: ETATensors, prep: ETAPrep, epochs: int = 18, bs: int = 512,
                lr: float = 2e-3, seed: int = 18, patience: int = 5):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    model = SpatioTemporalETANet(tr.num.shape[1], tr.seq.shape[2], prep.cardinalities)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.HuberLoss(delta=1.0)
    hist, best, best_state, bad = [], np.inf, None, 0
    y_va = va.y * prep.y_std + prep.y_mean
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for s, nm, c, y in _loader(tr, bs, True):
            opt.zero_grad()
            loss = loss_fn(model(s, nm, c), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y); n += len(y)
        model.eval()
        with torch.no_grad():
            vs, vn, vc, vy = map(torch.from_numpy, (va.seq, va.num, va.cat, va.y))
            vpred = model(vs, vn, vc)
            vloss = loss_fn(vpred, vy).item()
        vmae = float(np.mean(np.abs(vpred.numpy() * prep.y_std + prep.y_mean - y_va)))
        sched.step(vloss)
        hist.append({"epoch": ep, "train_loss": tot / n, "val_loss": vloss, "val_mae": vmae})
        if vmae < best - 1e-4:
            best, bad = vmae, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    n_params = sum(p.numel() for p in model.parameters())
    return model, pd.DataFrame(hist), {"train_seconds": time.perf_counter() - t0, "params": int(n_params),
                                       "best_val_mae": best, "epochs_run": len(hist)}
