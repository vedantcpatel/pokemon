"""The Bradley–Terry model with informative priors (see nn/docs/bt-priors.md), fitted at its posterior mode.

    logit P(A wins) = sum_A beta - sum_B beta + sum_{pairs in A} theta - sum_{pairs in B} theta
                      + sum_{a in A, b in B} delta_ab + side

    beta_i      ~ N(x_i' gamma,  tau_beta^2)     x_i: base stats, types, log Smogon usage
    theta_ab    ~ N(s_ab' kappa, tau_theta^2)    s_ab: Smogon teammate log-lift, partner statements
    delta_ab    ~ N(m_ab' lambda, tau_delta^2)   m_ab: damage exchange, 1v1, speed order, Smogon counter
                                                 score, written-analysis verdict (antisymmetric)

Everything is at the species level, like the Bradley–Terry model of ``bt/model/model.qmd``.  m_ab and
s_ab are averaged over the training games in which the two species met (they describe the sets people
actually ran, not who won).  Writing beta = x'gamma + u, theta = s'kappa + v, delta = m'lambda + w turns
the posterior mode into a penalised logistic regression: u, v, w get ridge penalties 1 / tau^2 (set by
scaling their columns), gamma, kappa, lambda a light one.  The taus are chosen on the validation games.
With every tau large and no features this is the ridge Bradley–Terry model; with the taus at zero it is
a regression on the features alone.
"""

from __future__ import annotations

import itertools
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from .benchmark import _pairs_within, _pairs_across, _counts
from .data import Dataset, TYPES
from .train import metrics, paired_difference

SOURCES = ["calc_damage", "calc_1v1", "speed_edge", "smogon_counter", "text_beats"]


def species_covariates(ds: Dataset, reference, usage: pd.Series) -> Tuple[np.ndarray, List[str]]:
    """x_i for every species in the vocabulary (row 0 = the rare bucket, all zeros)."""
    ref = pd.read_csv(reference).drop_duplicates("species_id").set_index("species_id")
    names = ["base_hp", "base_atk", "base_def", "base_spa", "base_spd", "base_spe", "bst"]
    stats = ref[names].astype(float)
    stats = (stats - stats.mean()) / stats.std()
    cols = names + [f"type_{t}" for t in TYPES[:-1]] + ["log_usage"]
    X = np.zeros((len(ds.vocab["species"]), len(cols)), np.float32)
    lu = np.log(usage.clip(lower=1e-5))
    for k, s in enumerate(ds.vocab["species"]):
        if k == 0 or s not in ref.index:
            continue
        X[k, :7] = stats.loc[s].to_numpy()
        for t in (ref.loc[s, "type1"], ref.loc[s, "type2"]):
            if isinstance(t, str) and t in TYPES[:-1]:
                X[k, 7 + TYPES.index(t)] = 1.0
        X[k, -1] = lu.get(s, np.log(1e-5)) - np.log(1e-5)
    return X, cols


def species_pair_means(ds: Dataset, mats: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """m_ab per source: the average over training games of the pairing value of species a (team A) against
    species b (team B), made antisymmetric; a V x V table per source."""
    V = len(ds.vocab["species"])
    tr = ds.idx("train")
    a = np.repeat(ds.cat["species"][tr, 0][:, :, None], 6, 2).ravel()
    b = np.repeat(ds.cat["species"][tr, 1][:, None, :], 6, 1).ravel()
    out = {}
    for k in SOURCES:
        v = mats[k][tr].ravel().astype(np.float64)
        s = np.bincount(a * V + b, weights=v, minlength=V * V) - np.bincount(b * V + a, weights=v, minlength=V * V)
        n = np.bincount(a * V + b, minlength=V * V) + np.bincount(b * V + a, minlength=V * V)
        T = (s / np.maximum(n, 1)).reshape(V, V)
        T[0, :] = 0; T[:, 0] = 0
        out[k] = T
    return out


def species_within_means(ds: Dataset, chi: np.ndarray) -> np.ndarray:
    """s_ab (V x V x 2): Smogon log-lift and partner score averaged over the training sheets with both."""
    V = len(ds.vocab["species"])
    tr = ds.idx("train")
    pairs = list(itertools.combinations(range(6), 2))
    sp = ds.cat["species"][tr]
    S = np.zeros((V * V, 2)); n = np.zeros(V * V)
    for side in range(2):
        for k, (i, j) in enumerate(pairs):
            a, b = sp[:, side, i], sp[:, side, j]
            for code in (a * V + b, b * V + a):
                n += np.bincount(code, minlength=V * V)
                for f in range(2):
                    S[:, f] += np.bincount(code, weights=chi[tr, side, k, f], minlength=V * V)
    S = (S / np.maximum(n, 1)[:, None]).reshape(V, V, 2)
    S[0] = 0; S[:, 0] = 0
    return S


def design_blocks(ds: Dataset, X_sp: np.ndarray, M: Dict[str, np.ndarray], S: np.ndarray):
    """Per-game blocks, all team A minus team B (cross terms antisymmetric by construction)."""
    tr = ds.idx("train")
    V = len(ds.vocab["species"])
    sp = ds.cat["species"]
    U = _counts(sp[:, 0], V) - _counts(sp[:, 1], V)                          # species indicators
    Xb = X_sp[sp[:, 0]].sum(1) - X_sp[sp[:, 1]].sum(1)                        # sum of covariates
    col, m = _pairs_within(ds, tr)
    Vw = _counts(col[:, 0], m) - _counts(col[:, 1], m)                        # within-team pair indicators
    Ww = _pairs_across(ds, tr)                                                # cross-team pair indicators
    a = sp[:, 0][:, :, None]; b = sp[:, 1][:, None, :]
    Mc = np.stack([M[k][a, b].sum((1, 2)) for k in SOURCES], 1)               # sum of m over the 36 pairings
    pairs = list(itertools.combinations(range(6), 2))
    Sw = np.zeros((ds.n(), 2))
    for i, j in pairs:
        Sw += S[sp[:, 0, i], sp[:, 0, j]] - S[sp[:, 1, i], sp[:, 1, j]]
    G = sparse.csr_matrix((np.ones(ds.n()), (np.arange(ds.n()), ds.side_group)), shape=(ds.n(), len(ds.side_groups)))
    blocks = {"U": U.tocsr(), "X": Xb, "V": Vw.tocsr(), "S": Sw, "W": Ww, "M": Mc, "G": G}
    # standardise the dense feature blocks on the training games
    for k in ("X", "S", "M"):
        mu, sd = blocks[k][tr].mean(0), blocks[k][tr].std(0)
        sd[sd == 0] = 1
        blocks[k] = sparse.csr_matrix((blocks[k] - 0) / sd)       # no centring: antisymmetry needs 0 -> 0
    return blocks


def fit(ds: Dataset, blocks, scales: Dict[str, float], C=1.0):
    """Ridge logistic with one penalty per block: a block scaled by c has prior sd c * sqrt(C)."""
    from sklearn.linear_model import LogisticRegression
    names = [k for k in blocks if scales.get(k, 0) > 0]
    X = sparse.hstack([blocks[k] * scales[k] for k in names]).tocsr()
    tr = ds.idx("train")
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=500, tol=1e-5).fit(X[tr], ds.y[tr])
    p = m.predict_proba(X)[:, 1]
    sizes = [blocks[k].shape[1] for k in names]
    coef = dict(zip(names, np.split(m.coef_[0], np.cumsum(sizes)[:-1])))
    coef = {k: v * scales[k] for k, v in coef.items()}            # back to the unscaled columns
    return p, coef


VARIANTS = {
    # name: blocks that are on, and which taus are tuned
    "Bradley-Terry, species only (ridge)": ["U", "G"],
    "Bradley-Terry with pair terms (ridge, zero-centred)": ["U", "V", "W", "G"],
    "prior on species only": ["U", "X", "G"],
    "prior on species, pairs zero-centred": ["U", "X", "V", "W", "G"],
    "priors on species and pairs (full)": ["U", "X", "V", "S", "W", "M", "G"],
    "features only (all taus zero)": ["X", "S", "M", "G"],
}
GRID = [0.01, 0.03, 0.1, 0.3]


def tune(ds: Dataset, blocks, on: List[str], log=print):
    """Grid search on the validation games over tau_beta (the scale of U) and one shared tau for the pair
    departures V and W; the feature blocks and the side term get a light penalty (scale 3)."""
    va = ds.idx("valid")
    fixed = {k: 3.0 for k in on if k in ("X", "S", "M", "G")}
    u_grid = [0.03, 0.1, 0.3] if "U" in on else [None]
    p_grid = GRID if ("V" in on or "W" in on) else [None]
    best = None
    for su in u_grid:
        for sp_ in p_grid:
            scales = dict(fixed)
            if su is not None:
                scales["U"] = su
            if sp_ is not None:
                scales.update({k: sp_ for k in ("V", "W") if k in on})
            p, coef = fit(ds, blocks, scales)
            ll = metrics(p[va], ds.y[va])["logloss"]
            if best is None or ll < best[0]:
                best = (ll, p, coef, scales)
    log(f"   scales {best[3]}  valid {best[0]:.4f}")
    return best[1], best[2], best[3]


def run(ds: Dataset, build_out: Dict[str, object], reference, log=print, bt: Optional[pd.DataFrame] = None):
    t0 = time.time()
    X_sp, xcols = species_covariates(ds, reference, build_out["smogon"]["usage"])
    M = species_pair_means(ds, build_out["mats"])
    S = species_within_means(ds, build_out["chi"])
    blocks = design_blocks(ds, X_sp, M, S)
    log(f"blocks built ({(time.time() - t0) / 60:.0f} min): species {blocks['U'].shape[1]}, within pairs "
        f"{blocks['V'].shape[1]}, cross pairs {blocks['W'].shape[1]}")
    te = ds.idx("test"); y, grp = ds.y[te], ds.group[te]
    preds, coefs, rows = {}, {}, []
    for name, on in VARIANTS.items():
        p, coef, scales = tune(ds, blocks, on, log=log)
        preds[name], coefs[name] = p, coef
        rows.append({"model": name, **metrics(p[te], y), **{f"scale_{k}": v for k, v in scales.items()}})
        log(f"{name}: test {rows[-1]['logloss']:.4f}  ({(time.time() - t0) / 60:.0f} min)")
    base = preds["Bradley-Terry with pair terms (ridge, zero-centred)"]
    for r in rows:
        d = paired_difference(preds[r["model"]][te], base[te], y, grp)
        r.update({"minus_bt_pairs": d["diff"], "lo": d["ci"][0], "hi": d["ci"][1]})
    table = pd.DataFrame(rows)

    sub = None
    if bt is not None:
        idx = pd.Series(np.arange(ds.n()), index=ds.battle_id)
        r_ = idx.reindex(bt["battle_id"]).to_numpy()
        ok = ~np.isnan(r_)
        btk = bt[ok].reset_index(drop=True); r_ = r_[ok].astype(int)
        yb, gb = btk["y"].to_numpy().astype(float), btk["group"].to_numpy()
        ref = btk["bt_full_ridge"].to_numpy()
        srows = [{"model": "Bradley-Terry of model.qmd (top species only, ridge)", **metrics(ref, yb)}]
        for name, p in preds.items():
            d = paired_difference(p[r_], ref, yb, gb)
            srows.append({"model": name + " (all games)", **metrics(p[r_], yb), "minus_model_qmd": d["diff"],
                          "lo": d["ci"][0], "hi": d["ci"][1]})
        sub = pd.DataFrame(srows)

    full = coefs["priors on species and pairs (full)"]
    sp_tab = species_table(ds, X_sp, xcols, full, blocks)
    pair_tab = pair_table(ds, M, full)
    prior_tab = pd.DataFrame({"term": [f"gamma: {c}" for c in xcols] + ["kappa: smogon_log_lift", "kappa: partner_statements"]
                              + [f"lambda: {k}" for k in SOURCES],
                              "coef_per_sd": np.concatenate([full["X"], full["S"], full["M"]])})
    return table, sub, sp_tab, pair_tab, prior_tab, preds


def species_table(ds, X_sp, xcols, coef, blocks):
    """Each species' strength beta = prior mean x'gamma + departure u (log-odds per team slot)."""
    tr = ds.idx("train")
    Xb_raw = X_sp[ds.cat["species"][:, 0]].sum(1) - X_sp[ds.cat["species"][:, 1]].sum(1)
    sd = Xb_raw[tr].std(0); sd[sd == 0] = 1
    prior = X_sp @ (coef["X"] / sd)
    u = coef["U"]
    counts = np.bincount(ds.cat["species"][tr].ravel(), minlength=len(ds.vocab["species"]))
    t = pd.DataFrame({"species_id": ds.vocab["species"], "prior_mean": prior, "departure": u, "beta": prior + u,
                      "train_slots": counts}).iloc[1:]
    return t.sort_values("beta", ascending=False)


def pair_table(ds, M, coef):
    """For the most common cross-team species pairs: the prior mean of delta from the outside sources
    (lambda' m_ab), on the scale of one pairing."""
    tr = ds.idx("train")
    V = len(ds.vocab["species"])
    a = ds.cat["species"][tr, 0][:, :, None]; b = ds.cat["species"][tr, 1][:, None, :]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    code = (lo * V + hi).ravel()
    n = np.bincount(code, minlength=V * V)
    top = np.argsort(n)[::-1][:300]
    rows = []
    Mc_sd = None
    for c in top:
        i, j = divmod(int(c), V)
        if i == 0 or j == 0 or i == j:
            continue
        rows.append({"a": ds.vocab["species"][i], "b": ds.vocab["species"][j], "meetings": int(n[c]),
                     **{k: float(M[k][i, j]) for k in SOURCES}})
    return pd.DataFrame(rows)


def export_prior_tables(ds: Dataset, build_out: Dict[str, object], reference) -> Dict[str, pd.DataFrame]:
    """The inputs of a fully Bayesian fit, for use outside Python: each species' covariates x_i, and for
    every pair of species that met (across teams) or shared a sheet (within a team) in the training games,
    its prior features.  Cross-team features are m(a, b) for a on one sheet against b on the other, so
    m(b, a) = -m(a, b); within-team features are symmetric."""
    V = len(ds.vocab["species"]); names = np.array(ds.vocab["species"]); tr = ds.idx("train")
    X_sp, xcols = species_covariates(ds, reference, build_out["smogon"]["usage"])
    slots = np.bincount(ds.cat["species"][tr].ravel(), minlength=V)
    species = pd.DataFrame(X_sp, columns=xcols).assign(species_id=names, train_slots=slots).iloc[1:]
    species = species[["species_id", "train_slots"] + xcols]
    M = species_pair_means(ds, build_out["mats"])
    a = ds.cat["species"][tr, 0][:, :, None]; b = ds.cat["species"][tr, 1][:, None, :]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    n = np.bincount((lo * V + hi)[(a != b)].ravel(), minlength=V * V).reshape(V, V)
    i, j = np.nonzero(np.triu(n, 1)); keep = (i > 0) & (j > 0); i, j = i[keep], j[keep]
    cross = pd.DataFrame({"a": names[i], "b": names[j], "train_meetings": n[i, j],
                          **{k: M[k][i, j] for k in SOURCES}})
    S = species_within_means(ds, build_out["chi"])
    sp = np.sort(ds.cat["species"][tr], -1); p_, q_ = np.triu_indices(6, 1)
    w = np.bincount((sp[..., p_] * V + sp[..., q_]).ravel(), minlength=V * V).reshape(V, V)
    i, j = np.nonzero(np.triu(w, 1)); keep = i > 0; i, j = i[keep], j[keep]
    within = pd.DataFrame({"a": names[i], "b": names[j], "train_sheets": w[i, j],
                           "smogon_log_lift": S[i, j, 0], "partner_statements": S[i, j, 1]})
    return {"species": species, "cross_pairs": cross, "within_pairs": within}

