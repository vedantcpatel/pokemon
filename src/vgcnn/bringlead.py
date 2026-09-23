"""Model 3: bring / lead prediction.

One sample = one player in one game.  Targets: which 4 of the six were brought (only when all 4
were seen, i.e. the game lasted long enough to reveal them) and which 2 led (always known).
"""

from __future__ import annotations

import time
from itertools import combinations
from typing import Dict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Dataset
from .model import BringLeadNet
from .train import batch

BRING_INDEX = {c: i for i, c in enumerate(combinations(range(6), 4))}
LEAD_INDEX = {c: i for i, c in enumerate(combinations(range(6), 2))}


def samples(ds: Dataset, rows: np.ndarray):
    """(game row, side, bring target or -1, lead target or -1) for every player in ``rows``."""
    g = np.repeat(rows, 2)
    side = np.tile([0, 1], len(rows))
    br = ds.brought[g, side]; ld = ds.lead[g, side]
    bring_t = np.array([BRING_INDEX.get(tuple(np.flatnonzero(x)), -1) for x in br])
    lead_t = np.array([LEAD_INDEX.get(tuple(np.flatnonzero(x)), -1) for x in ld])
    return g, side, bring_t, lead_t


def _set_metrics(pred_sets: np.ndarray, true_mask: np.ndarray, k: int) -> Dict[str, float]:
    """pred_sets, true_mask: (n, 6) bool."""
    overlap = (pred_sets & true_mask).sum(1)
    return {"exact": float(np.mean(overlap == k)), "overlap": float(np.mean(overlap)), "n": int(len(overlap))}


def naive_baseline(ds: Dataset, rows: np.ndarray) -> Dict[str, Dict[str, float]]:
    """Bring the four (lead the two) species with the highest training bring (lead) rate."""
    tr = ds.idx("train")
    sp = ds.cat["species"][tr].ravel()
    bring_rate = pd.Series(ds.brought[tr].ravel()).groupby(sp).mean()
    lead_rate = pd.Series(ds.lead[tr].ravel()).groupby(sp).mean()
    g, side, bt, lt = samples(ds, rows)
    s = ds.cat["species"][g, side]                                   # (n, 6)
    br = bring_rate.reindex(s.ravel()).fillna(bring_rate.mean()).to_numpy().reshape(s.shape)
    lr = lead_rate.reindex(s.ravel()).fillna(lead_rate.mean()).to_numpy().reshape(s.shape)
    top = lambda r, k: np.argsort(-r, axis=1, kind="stable")[:, :k]
    pred_b = np.zeros_like(br, dtype=bool); np.put_along_axis(pred_b, top(br, 4), True, axis=1)
    pred_l = np.zeros_like(lr, dtype=bool); np.put_along_axis(pred_l, top(lr, 2), True, axis=1)
    known = bt >= 0
    return {"bring": _set_metrics(pred_b[known], ds.brought[g, side][known], 4),
            "lead": _set_metrics(pred_l, ds.lead[g, side], 2)}


def _sample_batch(ds, g, side, bt, lt):
    b = batch(ds, g)
    return b, torch.from_numpy(side), torch.from_numpy(bt), torch.from_numpy(lt)


def _loss(model, b, own, bt, lt):
    bring_logits, lead_logits = model(b, own)
    loss = F.cross_entropy(lead_logits, lt.clamp(min=0), reduction="none") * (lt >= 0)
    known = bt >= 0
    if known.any():
        loss = loss + F.cross_entropy(bring_logits, bt.clamp(min=0), reduction="none") * known
    return loss.mean()


@torch.no_grad()
def predict_sets(model: BringLeadNet, ds: Dataset, g, side, size=4096):
    model.eval()
    pb, pl = [], []
    for i in range(0, len(g), size):
        b = batch(ds, g[i:i + size])
        bl, ll = model(b, torch.from_numpy(side[i:i + size]))
        pb.append(torch.softmax(bl, -1).numpy()); pl.append(torch.softmax(ll, -1).numpy())
    return np.concatenate(pb), np.concatenate(pl)


def evaluate_sets(model, ds: Dataset, rows: np.ndarray) -> Dict[str, Dict[str, float]]:
    from .model import BRING_SETS, LEAD_SETS
    g, side, bt, lt = samples(ds, rows)
    pb, pl = predict_sets(model, ds, g, side)
    out = {}
    for name, p, t, sets, k in (("bring", pb, bt, BRING_SETS.numpy().astype(bool), 4),
                                ("lead", pl, lt, LEAD_SETS.numpy().astype(bool), 2)):
        known = t >= 0
        pred = sets[p.argmax(1)][known]
        true = sets[t[known]]
        m = _set_metrics(pred, true, k)
        m["logloss"] = float(-np.mean(np.log(np.clip(p[known, t[known]], 1e-9, 1))))
        out[name] = m
    return out


def fit_bringlead(ds: Dataset, epochs=20, size=1024, lr=1e-3, weight_decay=1e-4, patience=4, seed=0, log=print):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = BringLeadNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    g_tr, s_tr, b_tr, l_tr = samples(ds, ds.idx("train"))
    g_va, s_va, b_va, l_va = samples(ds, ds.idx("valid"))
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        t0 = time.time(); model.train()
        perm = rng.permutation(len(g_tr)); tot = 0.0
        for i in range(0, len(perm), size):
            j = perm[i:i + size]
            b, own, bt, lt = _sample_batch(ds, g_tr[j], s_tr[j], b_tr[j], l_tr[j])
            loss = _loss(model, b, own, bt, lt)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(j)
        model.eval()
        with torch.no_grad():
            va_loss = []
            for i in range(0, len(g_va), 4096):
                sl = slice(i, i + 4096)
                b, own, bt, lt = _sample_batch(ds, g_va[sl], s_va[sl], b_va[sl], l_va[sl])
                va_loss.append(_loss(model, b, own, bt, lt).item() * len(bt))
        v = sum(va_loss) / len(g_va)
        log(f"bring/lead epoch {ep + 1:2d}  train {tot / len(g_tr):.4f}  valid {v:.4f}  ({time.time() - t0:.0f}s)")
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    return model


@torch.no_grad()
def species_bring_table(model: BringLeadNet, ds: Dataset, rows: np.ndarray) -> pd.DataFrame:
    """Per species: observed bring rate, predicted bring probability, and how much the predicted
    probability moves with the opponent (sd across games) — the 'matchup-dependence' of a Pokemon."""
    from .model import BRING_SETS
    g, side, bt, _ = samples(ds, rows)
    pb, _ = predict_sets(model, ds, g, side)
    member_p = pb @ BRING_SETS.numpy()                                 # (n, 6) P(member brought)
    sp = np.array(ds.vocab["species"])[ds.cat["species"][g, side]].ravel()
    df = pd.DataFrame({"species_id": sp, "p_bring": member_p.ravel(),
                       "brought": ds.brought[g, side].ravel(), "known": np.repeat(bt >= 0, 6)})
    df = df[df["species_id"] != ""]
    out = df.groupby("species_id").agg(slots=("p_bring", "size"), p_bring_mean=("p_bring", "mean"),
                                       p_bring_sd=("p_bring", "std"))
    out["observed_bring_rate"] = df[df["known"]].groupby("species_id")["brought"].mean()
    return out.sort_values("slots", ascending=False)
