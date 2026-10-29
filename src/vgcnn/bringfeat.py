"""Expected-bring matchup features: the matchups weighted by who is likely to be brought and to lead.

Model 3 (``bringlead``) predicts, from both sheets alone, how likely each Pokémon is to be among its
player's four and among the two leads.  Those probabilities weight the 36 pairings, giving the expected
four-versus-four and opening two-versus-two matchup for each source:

    bring4_<source> = sum_ij  b_i^A b_j^B m_ij / sum_ij b_i^A b_j^B
    lead2_<source>  = the same with the lead probabilities

These use only the sheets, so they are pre-game features.  On the training games the probabilities are
cross-fitted (two folds by series), so a game's own brings never inform its feature.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .data import Dataset


def bring_probabilities(ds: Dataset, cache: Path, epochs=12, log=print) -> Tuple[np.ndarray, np.ndarray]:
    """(N, 2, 6) probabilities of being brought and of leading."""
    cache = Path(cache)
    if cache.exists():
        z = np.load(cache)
        return z["bring"], z["lead"]
    from .bringlead import fit_bringlead, predict_sets
    from .model import BRING_SETS, LEAD_SETS
    n = ds.n()
    fold = np.array([sum(str(g).encode()) % 2 for g in ds.group])      # by series, the same on every run
    train = ds.split == "train"
    g = np.repeat(np.arange(n), 2); side = np.tile([0, 1], n)
    bring = np.zeros((n, 2, 6)); lead = np.zeros((n, 2, 6))
    for k in (0, 1):
        d = ds.subset(np.arange(n))
        d.split = np.where(train & (fold != k), "train", np.where(train, "holdout", ds.split))
        log(f"bring/lead fold {k}: {int((d.split == 'train').sum()):,} training games")
        m = fit_bringlead(d, epochs=epochs, log=lambda *a: None)
        pb, pl = predict_sets(m, ds, g, side)
        mb = (pb @ BRING_SETS.numpy()).reshape(n, 2, 6)
        ml = (pl @ LEAD_SETS.numpy()).reshape(n, 2, 6)
        held = train & (fold == k)                    # out of fold for this model
        bring[held], lead[held] = mb[held], ml[held]
        bring[~train] += mb[~train] / 2; lead[~train] += ml[~train] / 2   # the two models averaged
    np.savez_compressed(cache, bring=bring.astype(np.float32), lead=lead.astype(np.float32))
    return bring, lead


def bring_features(mats: Dict[str, np.ndarray], bring: np.ndarray, lead: np.ndarray) -> pd.DataFrame:
    out = {}
    for name, w in (("bring4", bring), ("lead2", lead)):
        ww = w[:, 0][:, :, None] * w[:, 1][:, None, :]
        tot = np.maximum(ww.sum((1, 2)), 1e-9)
        for k, m in mats.items():
            out[f"{name}_{k}"] = (ww * m).sum((1, 2)) / tot
    return pd.DataFrame(out)
