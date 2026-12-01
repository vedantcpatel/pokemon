"""Are matchups between teams transitive?

Empirical check (no model): take the K most-played exact 6-species sheets of a regulation, and for
every pair of them that met at least ``min_games`` times the observed log-odds that one beats the
other.  Fit one strength per sheet by weighted least squares, y_ij ~ s_i - s_j (the gradient, or
transitive, part of the Hodge decomposition).  What is left over is the non-transitive part
(cycles).  Under a purely transitive truth the weighted residual sum of squares is sampling noise,
so it is compared with a parametric bootstrap that simulates results from the fitted strengths.

Model check: the same decomposition applied to the matrix of predicted log-odds between those
sheets from a fitted outcome model (model 1 is transitive by construction; the team-vs-team model is
free not to be).
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import torch

from .data import Dataset
from .train import batch


def _sheet_games(ds: Dataset, first_game_only=True):
    """One row per game: sheet of p1, sheet of p2, p1 won.  By default only game 1 of each Bo3
    series is kept: later games repeat the same two players and sheets, so they are not independent
    results and would make the binomial noise model too optimistic."""
    g = pd.DataFrame({"a": ds.sheet_key[:, 0], "b": ds.sheet_key[:, 1], "y": ds.y})
    return g[ds.game_number == 1] if first_game_only else g


def top_sheets(ds: Dataset, k: int) -> list:
    counts = pd.Series(ds.sheet_key.ravel()).value_counts()
    return counts.index[:k].tolist()


def _largest_component(nodes, edges):
    parent = {n: n for n in nodes}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for i, j in edges:
        parent[find(i)] = find(j)
    roots = pd.Series([find(n) for n in nodes])
    keep = roots.value_counts().index[0]
    return {n for n, r in zip(nodes, roots) if r == keep}


def _fit_gradient(i, j, y, w, n_nodes):
    """Weighted least squares y ~ s_i - s_j with sum(s) = 0. Returns s and weighted residuals."""
    D = np.zeros((len(y), n_nodes))
    D[np.arange(len(y)), i] = 1; D[np.arange(len(y)), j] = -1
    D = np.vstack([D, np.ones(n_nodes)])                       # identifiability: strengths sum to 0
    yy = np.append(y, 0.0); ww = np.append(w, 1.0)
    sw = np.sqrt(ww)
    s, *_ = np.linalg.lstsq(D * sw[:, None], yy * sw, rcond=None)
    r = y - (s[i] - s[j])
    return s, r


def empirical(ds: Dataset, k=60, min_games=5, n_boot=500, seed=0, first_game_only=True) -> Dict[str, float]:
    top = set(top_sheets(ds, k))
    g = _sheet_games(ds, first_game_only)
    g = g[g.a.isin(top) & g.b.isin(top) & (g.a != g.b)]
    lo = np.where(g.a < g.b, g.a, g.b); hi = np.where(g.a < g.b, g.b, g.a)
    lo_won = np.where(g.a < g.b, g.y, 1 - g.y)
    pairs = pd.DataFrame({"lo": lo, "hi": hi, "w": lo_won}).groupby(["lo", "hi"]).agg(n=("w", "size"), w=("w", "sum"))
    pairs = pairs[pairs.n >= min_games].reset_index()
    if len(pairs) < 10:
        return {"k": k, "edges": int(len(pairs)), "note": "too few pairs of top sheets met often enough"}
    comp = _largest_component(sorted(set(pairs.lo) | set(pairs.hi)), list(zip(pairs.lo, pairs.hi)))
    pairs = pairs[pairs.lo.isin(comp) & pairs.hi.isin(comp)].reset_index(drop=True)
    nodes = sorted(comp); ix = {n: t for t, n in enumerate(nodes)}
    i = pairs.lo.map(ix).to_numpy(); j = pairs.hi.map(ix).to_numpy()
    n = pairs.n.to_numpy().astype(float)

    def stats(wins):
        p = (wins + 0.5) / (n + 1)
        y = np.log(p / (1 - p))
        w = 1 / ((n + 1) / ((wins + 0.5) * (n - wins + 0.5)))       # inverse delta-method variance
        s, r = _fit_gradient(i, j, y, w, len(nodes))
        return s, float(np.sum(w * r ** 2)), float(np.sum(w * y ** 2))

    s, rss, tss = stats(pairs.w.to_numpy().astype(float))
    rng = np.random.default_rng(seed)
    p_fit = 1 / (1 + np.exp(-(s[i] - s[j])))
    boot = np.array([stats(rng.binomial(n.astype(int), p_fit).astype(float))[1] for _ in range(n_boot)])
    return {"k": k, "first_game_only": first_game_only, "sheets": len(nodes), "edges": int(len(pairs)),
            "games": int(n.sum()),
            "transitive_share": 1 - rss / tss, "rss_weighted": rss, "df": int(len(pairs) - len(nodes) + 1),
            "rss_expected_if_transitive": float(boot.mean()),
            "excess_rss": rss - float(boot.mean()),
            "p_value": float((np.sum(boot >= rss) + 1) / (n_boot + 1))}


@torch.no_grad()
def model_matrix(model, ds: Dataset, k=60) -> Dict[str, float]:
    """Predicted log-odds between the k most-played sheets (each represented by its most recent
    game's full configuration) and the share of it that is transitive."""
    sheets = top_sheets(ds, k)
    rep = {}
    for r in range(ds.n() - 1, -1, -1):
        for s in (0, 1):
            key = ds.sheet_key[r, s]
            if key in sheets and key not in rep:
                rep[key] = (r, s)
        if len(rep) == len(sheets):
            break
    sheets = [s for s in sheets if s in rep]
    K = len(sheets)
    rows = np.array([rep[s][0] for s in sheets]); sides = np.array([rep[s][1] for s in sheets])
    one = batch(ds, rows)
    pick = lambda t: t[np.arange(K), sides]                          # (K, ...) this sheet's side
    ii, jj = np.meshgrid(np.arange(K), np.arange(K), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    b = {"cat": {k2: torch.stack([pick(v)[ii], pick(v)[jj]], 1) for k2, v in one["cat"].items()},
         "stats": torch.stack([pick(one["stats"])[ii], pick(one["stats"])[jj]], 1),
         "types": torch.stack([pick(one["types"])[ii], pick(one["types"])[jj]], 1),
         "side_group": torch.full((K * K,), int(np.bincount(ds.side_group).argmax())),
         "elo": torch.zeros(K * K), "status": torch.zeros((K * K, 2, 6), dtype=torch.long)}
    model.eval()
    L = model(b).numpy().reshape(K, K)
    L = (L - L.T) / 2                                                 # remove the (constant) side term
    s = L.mean(1)                                                     # least-squares strengths on a complete graph
    resid = L - (s[:, None] - s[None, :])
    off = ~np.eye(K, dtype=bool)
    return {"k": K, "transitive_share": float(1 - (resid[off] ** 2).sum() / (L[off] ** 2).sum()),
            "mean_abs_logodds": float(np.abs(L[off]).mean()), "mean_abs_nontransitive": float(np.abs(resid[off]).mean())}


def _fit_logistic(idx_pos, idx_neg, n_par, x, y, ridge, beta0=0.0):
    """Maximise sum log-lik of y ~ Bernoulli(sigmoid(theta[idx_pos] - theta[idx_neg] + beta * x)) minus
    ridge/2 * |theta|^2.  idx_neg may be -1 (no term).  Returns (theta, beta, log-lik)."""
    from scipy.optimize import minimize
    neg = idx_neg >= 0

    def f(params):
        th, b = params[:-1], params[-1]
        z = th[idx_pos] - np.where(neg, th[np.maximum(idx_neg, 0)], 0.0) + b * x
        p = 1 / (1 + np.exp(-z))
        ll = np.sum(y * z - np.logaddexp(0, z))
        r = y - p
        g = np.bincount(idx_pos, weights=r, minlength=n_par) - np.bincount(np.maximum(idx_neg, 0), weights=r * neg, minlength=n_par)
        g = np.append(g - ridge * th, np.sum(r * x))
        return -(ll - 0.5 * ridge * np.sum(th ** 2)), -g

    res = minimize(f, np.append(np.zeros(n_par), beta0), jac=True, method="L-BFGS-B")
    th, b = res.x[:-1], res.x[-1]
    z = th[idx_pos] - np.where(neg, th[np.maximum(idx_neg, 0)], 0.0) + b * x
    return th, b, float(np.sum(y * z - np.logaddexp(0, z)))


def empirical_elo(ds: Dataset, k=60, min_games=5, n_boot=200, ridge=0.1, seed=0) -> Dict[str, float]:
    """Skill-adjusted version of the empirical check, on rated first games of series between two of
    the k most-played sheets: one strength per sheet + Elo difference (transitive) against a separate
    effect for every pair of sheets + Elo difference (anything goes).  The deviance difference is
    compared with a parametric bootstrap from the transitive model."""
    top = set(top_sheets(ds, k))
    keep = (ds.game_number == 1) & ~np.isnan(ds.elo_diff)
    a, b = ds.sheet_key[:, 0], ds.sheet_key[:, 1]
    keep &= np.isin(a, list(top)) & np.isin(b, list(top)) & (a != b)
    rows = np.flatnonzero(keep)
    lo = np.where(a[rows] < b[rows], a[rows], b[rows]); hi = np.where(a[rows] < b[rows], b[rows], a[rows])
    sign = np.where(a[rows] < b[rows], 1.0, -1.0)                       # +1 when p1 holds the "lo" sheet
    y = np.where(sign > 0, ds.y[rows], 1 - ds.y[rows])                  # did the "lo" sheet win
    x = sign * ds.elo_diff[rows]                                        # Elo advantage of the "lo" sheet's player
    pair = pd.Series(list(zip(lo, hi)))
    counts = pair.map(pair.value_counts())
    ok = (counts >= min_games).to_numpy()
    lo, hi, y, x, pair = lo[ok], hi[ok], y[ok], x[ok], pair[ok].reset_index(drop=True)
    if len(y) < 200:
        return {"k": k, "games": int(len(y)), "note": "too few rated games between top sheets"}
    nodes = sorted(set(lo) | set(hi)); ni = {s: i for i, s in enumerate(nodes)}
    i_lo = np.array([ni[s] for s in lo]); i_hi = np.array([ni[s] for s in hi])
    pairs = sorted(set(pair)); pi = {p: i for i, p in enumerate(pairs)}
    i_pair = np.array([pi[p] for p in pair]); none = np.full(len(y), -1)

    def both(yy):
        th, b, ll_a = _fit_logistic(i_lo, i_hi, len(nodes), x, yy, ridge)
        _, _, ll_b = _fit_logistic(i_pair, none, len(pairs), x, yy, ridge, beta0=b)
        return th, b, 2 * (ll_b - ll_a)

    th, beta, dev = both(y.astype(float))
    p_a = 1 / (1 + np.exp(-(th[i_lo] - th[i_hi] + beta * x)))
    rng = np.random.default_rng(seed)
    boot = np.array([both(rng.binomial(1, p_a).astype(float))[2] for _ in range(n_boot)])
    return {"k": k, "sheets": len(nodes), "pairs": len(pairs), "games": int(len(y)), "elo_coef_per_400": float(beta),
            "deviance_pairs_vs_transitive": float(dev), "deviance_expected_if_transitive": float(boot.mean()),
            "p_value": float((np.sum(boot >= dev) + 1) / (n_boot + 1))}
