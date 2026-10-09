"""Matchup and synergy features built from outside knowledge rather than learned per pair.

For each game, team A = p1 and team B = p2.  Every feature is antisymmetric: swapping the two teams
flips its sign, so a model on these features has no built-in side advantage beyond its side term.

Cross-team features score each of the 36 (a in A, b in B) pairings with a matchup function m(a, b)
(m(b, a) = -m(a, b)) and summarise the 6x6 table three ways:
  mean   average of m(a, b)
  answer for each b, the best a against it, averaged over b; minus the same for B
  holes  number of b with no a that beats it (best m(a, b) < 0); B's count minus A's
Within-team features score the 15 pairs on a team with a synergy function and take A minus B.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

from .data import Dataset
from .smogon import to_id


def sheet_fields(ds: Dataset) -> Dict[str, np.ndarray]:
    """species / item / ability / moves / tera as (N, 2, 6) arrays of ids, plus ``code`` (N, 2, 6), the
    index of each slot's configuration in ``unique`` (one dict of fields per distinct configuration).
    Built on the distinct configurations, so the per-slot arrays share their strings."""
    keys = np.where(pd.isna(ds.config_key), "||||", ds.config_key).ravel()
    codes, uniq = pd.factorize(keys)
    split = [u.split("|") for u in uniq]
    out = {"code": codes.reshape(ds.config_key.shape), "unique": {}}
    for i, name in enumerate(["species", "item", "ability", "moves", "tera"]):
        col = [s[i] for s in split]
        if name in ("item", "ability", "tera"):
            col = [to_id(c) for c in col]
        elif name == "moves":
            col = [",".join(to_id(m) for m in c.split(",")) for c in col]
        u = np.array(col, dtype=object)
        out["unique"][name] = u
        out[name] = u[out["code"]]
    return out


def summarise_cross(m: np.ndarray, prefix: str) -> Dict[str, np.ndarray]:
    """m: (N, 6, 6) matchup of A's member i against B's member j, antisymmetric in the teams."""
    mean = m.mean((1, 2))
    best_a = m.max(1)                      # (N, 6): A's best answer to each b
    best_b = (-m).max(2)                   # (N, 6): B's best answer to each a
    answer = best_a.mean(1) - best_b.mean(1)
    holes = (best_b < 0).sum(1) - (best_a < 0).sum(1)
    return {f"{prefix}_mean": mean, f"{prefix}_answer": answer, f"{prefix}_holes": holes.astype(float)}


def pair_lookup(sp: np.ndarray, table: pd.Series, default: float = 0.0) -> np.ndarray:
    """table indexed by (x, y) -> value; returns (N, 6, 6) of table[(sp_a[i], sp_b[j])]."""
    d = table.to_dict()
    n = sp.shape[0]
    out = np.full((n, 6, 6), default, dtype=float)
    for i in range(6):
        for j in range(6):
            out[:, i, j] = [d.get((a, b), default) for a, b in zip(sp[:, 0, i], sp[:, 1, j])]
    return out


def within_lookup(sp_team: np.ndarray, table: pd.Series, default: float = 0.0) -> np.ndarray:
    """(N, 6) species -> (N,) mean over the 15 pairs of table[(x, y)] (table symmetric)."""
    d = table.to_dict()
    tot = np.zeros(sp_team.shape[0])
    for i in range(6):
        for j in range(i + 1, 6):
            tot += [d.get((a, b), d.get((b, a), default)) for a, b in zip(sp_team[:, i], sp_team[:, j])]
    return tot / 15.0


def smogon_features(ds: Dataset, sm: Dict[str, object], sp: Optional[np.ndarray] = None,
                    min_meetings: float = 50.0, prior: float = 100.0) -> pd.DataFrame:
    """Features from Smogon's usage statistics for the months before the validation games."""
    if sp is None:
        sp = sheet_fields(ds)["species"]
    cc = sm["counters"]
    cc = cc[cc["meetings"] >= min_meetings].copy()
    # shrink each rate toward 0.5 with a prior worth `prior` meetings, then put it on the logit scale
    p = (cc["p_target_out"] * cc["meetings"] + 0.5 * prior) / (cc["meetings"] + prior)
    cc["z"] = np.log(p / (1 - p))
    beats = cc.set_index(["answer", "target"])["z"]             # how often `answer` removes `target`
    # m(a, b) = how much a removes b minus how much b removes a
    rev = beats.copy(); rev.index = rev.index.swaplevel()
    both = pd.concat([beats.rename("ab"), rev.rename("ba")], axis=1).fillna(0.0)
    m_tab = (both["ab"] - both["ba"])
    m = pair_lookup(sp, m_tab)
    feats = summarise_cross(m, "smogon_counter")

    tm = sm["teammates"].copy()
    usage = sm["usage"]
    w = tm["species"].map(usage)
    # shrink the lift toward 1 for rarely used species
    n_eff = w * 1e4
    tm["log_lift"] = np.log((tm["lift"] * n_eff + prior) / (n_eff + prior))
    lift = tm.set_index(["species", "mate"])["log_lift"]
    lift = lift.groupby(level=[0, 1]).mean()
    sym = pd.concat([lift, lift.swaplevel()], axis=1).mean(axis=1)
    sym = sym.groupby(level=[0, 1]).mean()
    feats["smogon_teammates"] = within_lookup(sp[:, 0], sym) - within_lookup(sp[:, 1], sym)
    lu = np.log(usage.clip(lower=1e-5)).to_dict()
    lmin = np.log(1e-5)
    team_u = np.vectorize(lambda s: lu.get(s, lmin))(sp)
    feats["smogon_usage"] = team_u[:, 0].mean(1) - team_u[:, 1].mean(1)
    return pd.DataFrame(feats)


def text_features(ds: Dataset, partner: pd.Series, beats: pd.Series, sp: Optional[np.ndarray] = None) -> pd.DataFrame:
    """Features from the relations stated in Smogon's written analyses (see ``dex_text``)."""
    if sp is None:
        sp = sheet_fields(ds)["species"]
    m = pair_lookup(sp, np.sign(beats) * np.log1p(beats.abs()))
    feats = summarise_cross(m, "text_beats")
    feats["text_beats_count"] = ((m > 0).sum((1, 2)) - (m < 0).sum((1, 2))).astype(float)
    pt = np.log1p(partner)
    feats["text_partner"] = within_lookup(sp[:, 0], pt) - within_lookup(sp[:, 1], pt)
    return pd.DataFrame(feats)


def masked_cross(m: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray, prefix: str) -> Dict[str, np.ndarray]:
    """``summarise_cross`` restricted to the members each side actually used (e.g. its two leads).

    m (N, 6, 6) as in ``summarise_cross``; mask_a, mask_b (N, 6) bool."""
    w = mask_a[:, :, None] & mask_b[:, None, :]
    cnt = np.maximum(w.sum((1, 2)), 1)
    mean = np.where(w, m, 0).sum((1, 2)) / cnt
    best_a = np.where(mask_a[:, :, None], m, -np.inf).max(1)             # A's best answer to each b
    best_b = np.where(mask_b[:, None, :], -m, -np.inf).max(2)            # B's best answer to each a
    best_a = np.where(np.isfinite(best_a), best_a, 0.0); best_b = np.where(np.isfinite(best_b), best_b, 0.0)
    nb, na = np.maximum(mask_b.sum(1), 1), np.maximum(mask_a.sum(1), 1)
    answer = (np.where(mask_b, best_a, 0).sum(1) / nb - np.where(mask_a, best_b, 0).sum(1) / na)
    return {f"{prefix}_mean": mean, f"{prefix}_answer": answer}
