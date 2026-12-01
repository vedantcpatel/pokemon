"""Why the Pokémon actually brought are not inputs, and what they would be worth.

reveal_table    a Pokémon counts as brought only if it was seen, so the number revealed depends on how the
                game went: win rate by how many of a side's Pokémon were revealed, and by the difference
                between the two sides.
actual_four     on the games where both sides revealed all four, the token ridge with the 36-pairing
                summaries, refitted on that subset, with the matchups restricted to the expected four
                (model 3), the actual leads, and the actual four.  How much knowing the four would add.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
from scipy import sparse

from . import matchups
from .benchmark import design, fit_ridge
from .bringfeat import bring_features
from .data import Dataset
from .train import metrics, paired_difference


def reveal_table(ds: Dataset) -> pd.DataFrame:
    n = ds.brought.sum(2)                                         # (N, 2) revealed per side
    won = np.stack([ds.y == 1, ds.y == 0], 1)
    by_side = (pd.DataFrame({"revealed": n.ravel(), "won": won.ravel()}).groupby("revealed")["won"]
               .agg(sides="size", win_rate="mean").reset_index())
    by_side.insert(0, "kind", "revealed by a side")
    by_side = by_side.rename(columns={"revealed": "value"})
    d = np.clip(n[:, 0] - n[:, 1], -2, 2)
    by_diff = (pd.DataFrame({"value": d, "won": ds.y == 1}).groupby("value")["won"]
               .agg(sides="size", win_rate="mean").reset_index())
    by_diff.insert(0, "kind", "A revealed minus B revealed (capped at ±2)")
    return pd.concat([by_side, by_diff], ignore_index=True)


def _summaries(mats: Dict[str, np.ndarray], mask_a=None, mask_b=None, prefix="") -> pd.DataFrame:
    cols = {}
    for k, m in mats.items():
        if mask_a is None:
            s = matchups.summarise_cross(m, prefix + k); s.pop(prefix + k + "_holes")
        else:
            s = matchups.masked_cross(m, mask_a, mask_b, prefix + k)
        cols.update(s)
    return pd.DataFrame(cols)


def actual_four(ds: Dataset, mats: Dict[str, np.ndarray], bring: np.ndarray, lead: np.ndarray, log=print) -> pd.DataFrame:
    all36 = _summaries(mats)
    expected = bring_features(mats, bring, lead)
    leads = _summaries(mats, ds.lead[:, 0], ds.lead[:, 1], "lead_")
    four = _summaries(mats, ds.brought[:, 0], ds.brought[:, 1], "actual4_")
    rows = np.flatnonzero((ds.brought.sum(2) == 4).all(1))
    d = ds.subset(rows)
    log(f"games with both fours revealed: {len(rows) / ds.n():.1%} ({len(rows):,}); test {int((d.split == 'test').sum()):,}")
    T = design(d, "tokens")
    tr, te = d.idx("train"), d.idx("test")

    def Z(*frames):
        F = pd.concat(frames, axis=1).iloc[rows].reset_index(drop=True)
        mu, sd = F.iloc[tr].mean(), F.iloc[tr].std().replace(0, 1)
        return sparse.csr_matrix(((F - mu) / sd).fillna(0).to_numpy(np.float32))

    variants = {"sheets and the 36-pairing summaries": [all36],
                "+ expected brings (model 3)": [all36, expected],
                "+ the actual leads' 2v2": [all36, expected, leads],
                "+ the actual four's 4v4": [all36, expected, four]}
    y, g = d.y[te], d.group[te]
    preds, out = {}, []
    for name, frames in variants.items():
        X = sparse.hstack([T, Z(*frames)]).tocsr()
        m, e = fit_ridge(X, d, Cs=(0.003, 0.01, 0.03))
        preds[name] = m.predict_proba(X[te])[:, 1]
        out.append({"model": name, **metrics(preds[name], y), "C": e["C"]})
        log(f"{name}: test {out[-1]['logloss']:.4f}")
    base = preds["+ expected brings (model 3)"]
    for r in out:
        p = paired_difference(preds[r["model"]], base, y, g)
        r.update({"minus_expected_brings": p["diff"], "lo": p["ci"][0], "hi": p["ci"][1]})
    return pd.DataFrame(out)
