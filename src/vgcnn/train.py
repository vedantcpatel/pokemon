"""Training, evaluation, baselines and rating extraction for the outcome models (models 1 and 2)."""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Dataset
from .model import AdditiveRatingNet, SynergyNet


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


def paired_difference(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray, group: np.ndarray, n_boot=500,
                      seed=0) -> Dict[str, float]:
    """Log-loss of model a minus model b on the same games, with a series-clustered 95 % interval.
    Negative = a is better."""
    rng = np.random.default_rng(seed)
    ll = lambda p: -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(np.clip(1 - p, 1e-6, 1)))
    d = ll(p_a) - ll(p_b)
    codes, inv = np.unique(group, return_inverse=True)
    g_d = np.bincount(inv, weights=d); g_n = np.bincount(inv)
    boots = []
    for _ in range(n_boot):
        w = rng.multinomial(len(codes), np.full(len(codes), 1 / len(codes)))
        boots.append((w * g_d).sum() / (w * g_n).sum())
    return {"diff": float(d.mean()), "ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n": int(len(y))}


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
        out["elo_only"]["_p"] = m.predict_proba(ds.elo_diff[te_e, None])[:, 1]

    V = len(ds.vocab["species"])
    def species_matrix(rows):
        a = ds.cat["species"][rows]
        n = len(rows)
        data = np.concatenate([np.ones(n * 6), -np.ones(n * 6)])
        ii = np.concatenate([np.repeat(np.arange(n), 6)] * 2)
        jj = np.concatenate([a[:, 0].ravel(), a[:, 1].ravel()])
        X = sparse.csr_matrix((data, (ii, jj)), shape=(n, V))
        G = sparse.csr_matrix((np.ones(n), (np.arange(n), ds.side_group[rows])), shape=(n, len(ds.side_groups)))
        return sparse.hstack([X, G]).tocsr()
    best = None
    va = ds.idx("valid")
    for C in (0.01, 0.03, 0.1, 0.3, 1.0):
        m = LogisticRegression(C=C, fit_intercept=False, max_iter=2000).fit(species_matrix(tr), y_tr)
        ll = metrics(m.predict_proba(species_matrix(va))[:, 1], ds.y[va])["logloss"]
        if best is None or ll < best[0]:
            best = (ll, C, m)
    out["ridge_species"] = metrics(best[2].predict_proba(species_matrix(te))[:, 1], y_te)
    out["ridge_species"]["C"] = best[1]

    wins: Dict[str, list] = {}
    for i in tr:
        for s in (0, 1):
            a = wins.setdefault(ds.sheet_key[i, s], [0.0, 0])
            a[0] += ds.y[i] if s == 0 else 1 - ds.y[i]
            a[1] += 1
    def team_wr(k):
        a = wins.get(k); return 0.5 if a is None else (a[0] + 2.5) / (a[1] + 5)
    p1 = np.array([team_wr(ds.sheet_key[i, 0]) for i in te]); p2 = np.array([team_wr(ds.sheet_key[i, 1]) for i in te])
    out["team_memorisation"] = metrics(np.clip(p1 / (p1 + p2), 0.02, 0.98), y_te)
    return out


# ----------------------------------------------------------------------------- batches and prediction

def batch(ds: Dataset, rows: np.ndarray) -> Dict[str, object]:
    return {"cat": {k: torch.from_numpy(v[rows]) for k, v in ds.cat.items()},
            "stats": torch.from_numpy(ds.stats[rows]),
            "types": torch.from_numpy(ds.types[rows]),
            "side_group": torch.from_numpy(ds.side_group[rows]),
            "elo": torch.from_numpy(np.nan_to_num(ds.elo_diff[rows], nan=0.0)),
            "status": torch.from_numpy(preview_status(ds, rows)),
            "y": torch.from_numpy(ds.y[rows])}


def preview_status(ds: Dataset, rows: np.ndarray) -> np.ndarray:
    """Team-preview status per Pokemon, (n, 2, 6): 0 = not brought / not seen, 1 = brought, 2 = lead."""
    return np.where(ds.lead[rows], 2, np.where(ds.brought[rows], 1, 0)).astype(np.int64)


@torch.no_grad()
def predict(model, ds: Dataset, rows: np.ndarray, size=8192) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(batch(ds, rows[i:i + size]))).numpy() for i in range(0, len(rows), size)]
    return np.concatenate(out) if out else np.zeros(0)


def evaluate(model, ds: Dataset, split="test", rows: Optional[np.ndarray] = None) -> Dict[str, object]:
    rows = ds.idx(split) if rows is None else rows
    p = predict(model, ds, rows); y = ds.y[rows]
    res = metrics(p, y)
    res.update(cluster_bootstrap(p, y, ds.group[rows]))
    train_sheets = set(ds.sheet_key[ds.idx("train")].ravel())
    seen = np.array([ds.sheet_key[i, 0] in train_sheets and ds.sheet_key[i, 1] in train_sheets for i in rows])
    unseen = np.array([ds.sheet_key[i, 0] not in train_sheets and ds.sheet_key[i, 1] not in train_sheets for i in rows])
    res["both_sheets_seen"] = metrics(p[seen], y[seen]) if seen.any() else None
    res["neither_sheet_seen"] = metrics(p[unseen], y[unseen]) if unseen.any() else None
    res["_p"] = p
    return res


# ----------------------------------------------------------------------------- training

def train_binary(model, ds: Dataset, train_rows: Optional[np.ndarray] = None, epochs=30, size=1024, lr=1e-3,
                 weight_decay=1e-4, patience=6, seed=0, log=print, tag=""):
    """Minimise binary cross-entropy on the winner; keep the epoch with the best validation log-loss.
    ``train_rows`` may repeat rows (bootstrap)."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    scalars = [p for n, p in model.named_parameters() if p.requires_grad and (n.endswith("elo_coef") or "side_bias" in n)]
    rest = [p for n, p in model.named_parameters() if p.requires_grad and not (n.endswith("elo_coef") or "side_bias" in n)]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": weight_decay},
                             {"params": scalars, "weight_decay": 0.0, "lr": 10 * lr}], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr = ds.idx("train") if train_rows is None else train_rows
    va = ds.idx("valid")
    best_state, best_ll, bad = None, np.inf, 0
    for ep in range(epochs):
        t0 = time.time()
        model.train()
        perm = rng.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), size):
            b = batch(ds, perm[i:i + size])
            loss = F.binary_cross_entropy_with_logits(model(b), b["y"])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b["y"])
        sched.step()
        ll = metrics(predict(model, ds, va), ds.y[va])["logloss"]
        log(f"{tag}epoch {ep + 1:2d}  train {tot / len(tr):.4f}  valid {ll:.4f}  ({time.time() - t0:.0f}s)")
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


def fit(ds: Dataset, seed=0, epochs=30, species_only=False, use_elo=False, train_rows=None, log=print,
        **kw) -> AdditiveRatingNet:
    """Model 1."""
    torch.manual_seed(seed)
    model = AdditiveRatingNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups),
                              species_only=species_only, use_elo=use_elo)
    if use_elo:
        # start the Elo coefficient at its logistic-regression value on the rated training games; a
        # single scalar moves too slowly under the network's learning rate otherwise
        from sklearn.linear_model import LogisticRegression
        tr = ds.idx("train") if train_rows is None else train_rows
        rated = tr[~np.isnan(ds.elo_diff[tr])]
        if len(rated) > 100:
            lr_fit = LogisticRegression().fit(ds.elo_diff[rated, None], ds.y[rated])
            with torch.no_grad():
                model.elo_coef.fill_(float(lr_fit.coef_[0, 0]))
    return train_binary(model, ds, train_rows=train_rows, epochs=epochs, seed=seed, log=log, **kw)


def fit_synergy(ds: Dataset, base: Optional[AdditiveRatingNet], kind="transformer", matchup_k=0, seed=0,
                epochs=30, log=print, **kw) -> SynergyNet:
    """Model 2: model 1 frozen, synergy (and optionally matchup) term trained on top.  With
    ``base=None`` the additive and synergy parts are trained jointly from scratch instead (a check
    that freezing f is not what keeps the synergy term small; its f is not identified)."""
    torch.manual_seed(seed)
    vs = {k: len(v) for k, v in ds.vocab.items()}
    joint = base is None
    if joint:
        base = AdditiveRatingNet(vs, len(ds.side_groups))
    model = SynergyNet(base, vs, kind=kind, matchup_k=matchup_k, freeze_base=not joint)
    return train_binary(model, ds, epochs=epochs, seed=seed, log=log, **kw)


# ----------------------------------------------------------------------------- ratings

@torch.no_grad()
def _rate_all(model: AdditiveRatingNet, ds: Dataset, size=4096):
    """f(p) for every slot of every game, (N, 2, 6), and the sum per side, (N, 2)."""
    model.eval()
    f = np.empty((ds.n(), 2, 6), dtype=np.float32)
    for i in range(0, ds.n(), size):
        rows = np.arange(i, min(i + size, ds.n()))
        b = batch(ds, rows)
        f[rows] = model.pokemon_rating(b["cat"], b["stats"], b["types"]).numpy()
    return f, f.sum(-1)


@torch.no_grad()
def synergy_all(model: SynergyNet, ds: Dataset, size=4096) -> np.ndarray:
    """g(team) for every side of every game, (N, 2)."""
    model.eval()
    g = np.empty((ds.n(), 2), dtype=np.float32)
    for i in range(0, ds.n(), size):
        rows = np.arange(i, min(i + size, ds.n()))
        b = batch(ds, rows)
        g[rows] = model.synergy(b["cat"], b["stats"], b["types"]).numpy()
    return g


def pokemon_ratings(model: AdditiveRatingNet, ds: Dataset) -> pd.DataFrame:
    """f(p) for every distinct configuration in the data, with how many team slots it filled."""
    f, _ = _rate_all(model, ds)
    f = f - f.mean()                       # 0 = the average team slot; only differences are identified
    keys = ds.config_key.ravel()
    df = pd.DataFrame({"config": keys, "rating": f.ravel(), "in_vocab": ds.cat["species"].ravel() > 0})
    games = df.groupby("config").size().rename("games")
    df = df.drop_duplicates("config").set_index("config").join(games).reset_index()
    df["species_id"] = df["config"].str.split("|").str[0]
    return df[["species_id", "config", "rating", "games", "in_vocab"]].sort_values("rating", ascending=False)


def species_ratings(config_df: pd.DataFrame) -> pd.DataFrame:
    """Usage-weighted mean of f over a species' configurations, plus its best configuration."""
    d = config_df.assign(w=config_df["rating"] * config_df["games"])
    g = d.groupby("species_id")
    out = pd.DataFrame({
        "rating": g["w"].sum() / g["games"].sum(),
        "best_config_rating": g["rating"].max(),
        "n_configs": g.size(),
        "games": g["games"].sum(),
        "in_vocab": g["in_vocab"].first(),
    })
    return out.sort_values("rating", ascending=False)


def team_ratings(model, ds: Dataset) -> pd.DataFrame:
    """s(team) for every distinct sheet (and, for model 2, its additive and synergy parts)."""
    if isinstance(model, SynergyNet):
        _, f_sum = _rate_all(model.base, ds)
        g = synergy_all(model, ds)
    else:
        _, f_sum = _rate_all(model, ds)
        g = np.zeros_like(f_sum)
    s = f_sum + g
    df = pd.DataFrame({"sheet": ds.sheet_key.ravel(), "strength": (s - s.mean()).ravel(),
                       "additive": (f_sum - f_sum.mean()).ravel(), "synergy": (g - g.mean()).ravel()})
    games = df.groupby("sheet").size().rename("games")
    df = df.drop_duplicates("sheet").set_index("sheet").join(games).reset_index()
    return df.sort_values("strength", ascending=False)


def pair_synergy(teams: pd.DataFrame, min_teams=30) -> pd.DataFrame:
    """For each pair of species, mean synergy g of the distinct sheets that contain both, minus what
    the two species' own average synergies predict (an interaction contrast; weighted by games)."""
    rows = []
    for sheet, g, n in zip(teams["sheet"], teams["synergy"], teams["games"]):
        sp = sheet.split("|")
        for i in range(len(sp)):
            for j in range(i + 1, len(sp)):
                rows.append((sp[i], sp[j], g, n))
    pairs = pd.DataFrame(rows, columns=["a", "b", "g", "n"])
    pairs["gw"] = pairs["g"] * pairs["n"]
    agg = pairs.groupby(["a", "b"]).agg(gw=("gw", "sum"), games=("n", "sum"), teams=("g", "size")).reset_index()
    agg["pair_mean"] = agg["gw"] / agg["games"]
    single = pd.concat([pairs[["a", "gw", "n"]].rename(columns={"a": "sp"}),
                        pairs[["b", "gw", "n"]].rename(columns={"b": "sp"})])
    single = single.groupby("sp").agg(gw=("gw", "sum"), n=("n", "sum"))
    single_mean = single["gw"] / single["n"]
    overall = float((teams["synergy"] * teams["games"]).sum() / teams["games"].sum())
    agg["expected"] = agg["a"].map(single_mean) + agg["b"].map(single_mean) - overall
    agg["interaction"] = agg["pair_mean"] - agg["expected"]
    agg = agg[agg["teams"] >= min_teams]
    return agg.drop(columns="gw").sort_values("interaction", ascending=False)
