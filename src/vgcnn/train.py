"""Training, evaluation, baselines and rating extraction for model 1."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Dataset
from .model import AdditiveRatingNet


# ----------------------------------------------------------------------------- metrics

def metrics(p: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "brier": float(np.mean((p - y) ** 2)),
            "accuracy": float(np.mean((p > 0.5) == (y > 0.5))),
            "n": int(len(y))}


def cluster_bootstrap(p: np.ndarray, y: np.ndarray, group: np.ndarray, n_boot=300, seed=0) -> Dict[str, list]:
    """95 % interval for log-loss and accuracy, resampling whole Bo3 series."""
    rng = np.random.default_rng(seed)
    codes, inv = np.unique(group, return_inverse=True)
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    acc = ((p > 0.5) == (y > 0.5)).astype(float)
    g_ll = np.bincount(inv, weights=ll); g_acc = np.bincount(inv, weights=acc); g_n = np.bincount(inv)
    out_ll, out_acc = [], []
    for _ in range(n_boot):
        w = rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes)))
        n = (w * g_n).sum()
        out_ll.append((w * g_ll).sum() / n); out_acc.append((w * g_acc).sum() / n)
    return {"logloss_ci": [float(np.percentile(out_ll, 2.5)), float(np.percentile(out_ll, 97.5))],
            "accuracy_ci": [float(np.percentile(out_acc, 2.5)), float(np.percentile(out_acc, 97.5))]}


# ----------------------------------------------------------------------------- baselines

def baselines(ds: Dataset) -> Dict[str, Dict[str, float]]:
    """Side rate, Elo-only logistic, ridge logistic on species, and team memorisation — all on the
    same test games as the network."""
    from sklearn.linear_model import LogisticRegression
    from scipy import sparse

    tr, te = ds.idx("train"), ds.idx("test")
    y_tr, y_te = ds.y[tr], ds.y[te]
    out = {}

    rate = pd.Series(y_tr).groupby(ds.side_group[tr]).mean()
    p = pd.Series(ds.side_group[te]).map(rate).fillna(y_tr.mean()).to_numpy()
    out["side_rate"] = metrics(p, y_te)

    has = ~np.isnan(ds.elo_diff)
    tr_e, te_e = tr[has[tr]], te[has[te]]
    if len(tr_e) > 200 and len(te_e) > 50:
        m = LogisticRegression().fit(ds.elo_diff[tr_e, None], ds.y[tr_e])
        out["elo_only"] = metrics(m.predict_proba(ds.elo_diff[te_e, None])[:, 1], ds.y[te_e])
        out["elo_only"]["note"] = "rated games only"

    V = len(ds.vocab["species"])
    def species_matrix(rows):
        a = ds.cat["species"][rows]                                     # (n, 2, 6)
        n = len(rows)
        data = np.concatenate([np.ones(n * 6), -np.ones(n * 6)])
        ii = np.concatenate([np.repeat(np.arange(n), 6)] * 2)
        jj = np.concatenate([a[:, 0].ravel(), a[:, 1].ravel()])
        X = sparse.csr_matrix((data, (ii, jj)), shape=(n, V))
        G = sparse.csr_matrix((np.ones(n), (np.arange(n), ds.side_group[rows])), shape=(n, len(ds.side_groups)))
        return sparse.hstack([X, G]).tocsr()
    best = None
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        m = LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(species_matrix(tr), y_tr)
        va = ds.idx("valid")
        ll = metrics(m.predict_proba(species_matrix(va))[:, 1], ds.y[va])["logloss"]
        if best is None or ll < best[0]:
            best = (ll, C, m)
    out["ridge_species"] = metrics(best[2].predict_proba(species_matrix(te))[:, 1], y_te)
    out["ridge_species"]["C"] = best[1]

    wr = {}
    for i in tr:
        for s in (0, 1):
            k = ds.sheet_key[i, s]; w = ds.y[i] if s == 0 else 1 - ds.y[i]
            a = wr.setdefault(k, [0.0, 0])
            a[0] += w; a[1] += 1
    def team_wr(k):
        a = wr.get(k); return 0.5 if a is None else (a[0] + 2.5) / (a[1] + 5)
    p1 = np.array([team_wr(ds.sheet_key[i, 0]) for i in te]); p2 = np.array([team_wr(ds.sheet_key[i, 1]) for i in te])
    out["team_memorisation"] = metrics(np.clip(p1 / (p1 + p2), 0.02, 0.98), y_te)
    return out


# ----------------------------------------------------------------------------- training

def _tensors(ds: Dataset, rows: np.ndarray):
    cat = {k: torch.from_numpy(v[rows]) for k, v in ds.cat.items()}
    return cat, torch.from_numpy(ds.stats[rows]), torch.from_numpy(ds.types[rows]), \
        torch.from_numpy(ds.side_group[rows]), torch.from_numpy(ds.y[rows])


@torch.no_grad()
def predict(model: AdditiveRatingNet, ds: Dataset, rows: np.ndarray, batch=8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(rows), batch):
        cat, stats, types, sg, _ = _tensors(ds, rows[i:i + batch])
        out.append(torch.sigmoid(model(cat, stats, types, sg)).numpy())
    return np.concatenate(out)


def evaluate(model: AdditiveRatingNet, ds: Dataset, split="test") -> Dict[str, object]:
    rows = ds.idx(split)
    p = predict(model, ds, rows); y = ds.y[rows]
    res = metrics(p, y)
    res.update(cluster_bootstrap(p, y, ds.group[rows]))
    train_sheets = set(ds.sheet_key[ds.idx("train")].ravel())
    seen = np.array([ds.sheet_key[i, 0] in train_sheets and ds.sheet_key[i, 1] in train_sheets for i in rows])
    unseen = np.array([ds.sheet_key[i, 0] not in train_sheets and ds.sheet_key[i, 1] not in train_sheets for i in rows])
    res["both_sheets_seen"] = metrics(p[seen], y[seen]) if seen.any() else None
    res["neither_sheet_seen"] = metrics(p[unseen], y[unseen]) if unseen.any() else None
    return res


def fit(ds: Dataset, seed=0, epochs=30, batch=1024, lr=1e-3, weight_decay=1e-4, patience=6,
        species_only=False, log=print) -> AdditiveRatingNet:
    torch.manual_seed(seed); np.random.seed(seed)
    vocab_sizes = {k: len(v) for k, v in ds.vocab.items()}
    model = AdditiveRatingNet(vocab_sizes, len(ds.side_groups), species_only=species_only)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr, va = ds.idx("train"), ds.idx("valid")
    best_state, best_ll, bad = None, np.inf, 0
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), batch):
            cat, stats, types, sg, y = _tensors(ds, perm[i:i + batch])
            logit = model(cat, stats, types, sg)
            loss = F.binary_cross_entropy_with_logits(logit, y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(y)
        sched.step()
        p_va = predict(model, ds, va)
        ll = metrics(p_va, ds.y[va])["logloss"]
        log(f"epoch {ep + 1:2d}  train {tot / len(tr):.4f}  valid {ll:.4f}  ({time.time() - t0:.0f}s)")
        if ll < best_ll - 1e-4:
            best_ll, bad = ll, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model


# ----------------------------------------------------------------------------- ratings

@torch.no_grad()
def _rate_all(model: AdditiveRatingNet, ds: Dataset, batch=4096):
    """f(p) for every slot of every game, (N, 2, 6), and s(team) for every side, (N, 2)."""
    model.eval()
    f = np.empty((ds.n(), 2, 6), dtype=np.float32)
    for i in range(0, ds.n(), batch):
        rows = np.arange(i, min(i + batch, ds.n()))
        cat, stats, types, _, _ = _tensors(ds, rows)
        f[rows] = model.pokemon_rating(cat, stats, types).numpy()
    return f, f.sum(-1)


def pokemon_ratings(model: AdditiveRatingNet, ds: Dataset) -> pd.DataFrame:
    """f(p) for every distinct configuration in the data, with how many games it appeared in."""
    f, _ = _rate_all(model, ds)
    f = f - f.mean()                       # 0 = the average team slot; only differences are identified
    keys = ds.config_key.ravel()
    df = pd.DataFrame({"config": keys, "rating": f.ravel(), "in_vocab": ds.cat["species"].ravel() > 0})
    games = df.groupby("config").size().rename("games")
    df = df.drop_duplicates("config").set_index("config").join(games).reset_index()
    df["species_id"] = df["config"].str.split("|").str[0]
    return df[["species_id", "config", "rating", "games", "in_vocab"]].sort_values("rating", ascending=False)


def species_ratings(config_df: pd.DataFrame) -> pd.DataFrame:
    g = config_df.groupby("species_id")
    out = pd.DataFrame({
        "rating": g.apply(lambda d: np.average(d["rating"], weights=d["games"])),
        "best_config_rating": g["rating"].max(),
        "n_configs": g.size(),
        "games": g["games"].sum(),
        "in_vocab": g["in_vocab"].first(),
    })
    return out.sort_values("rating", ascending=False)


def team_ratings(model: AdditiveRatingNet, ds: Dataset) -> pd.DataFrame:
    """s(team) for every distinct sheet in the data."""
    _, s = _rate_all(model, ds)
    s = s - s.mean()
    df = pd.DataFrame({"sheet": ds.sheet_key.ravel(), "strength": s.ravel()})
    games = df.groupby("sheet").size().rename("games")
    df = df.drop_duplicates("sheet").set_index("sheet").join(games).reset_index()
    return df.sort_values("strength", ascending=False)
