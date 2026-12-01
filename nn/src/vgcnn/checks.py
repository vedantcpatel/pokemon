"""Checks on the fitted models before writing up.

* Calibration: within bins of predicted probability, does the observed win rate match?  Also the
  calibration intercept and slope from a logistic regression of the outcome on the predicted
  log-odds (0 and 1 for a calibrated model; slope < 1 means over-confident).
* Turn-model feature importance: the rise in test log-loss when one group of state features is
  shuffled between test snapshots of the same turn number (permutation importance).  Groups that
  carry the same information (HP and fainted, say) share credit, so each number is how much the
  model relies on that group given the others, not what the group would be worth on its own.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from .train import metrics


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Equal-count bins of the predicted probability."""
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    df = pd.DataFrame({"bin": q, "p": p, "y": y})
    t = df.groupby("bin").agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()
    t["se"] = np.sqrt(t["observed"] * (1 - t["observed"]) / t["n"])
    return t


def _logit(p):
    return np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))


def calibration_summary(p: np.ndarray, y: np.ndarray, bins: int = 10, p_valid=None, y_valid=None) -> Dict[str, float]:
    """With validation predictions, also the test log-loss after recalibrating (intercept and slope
    on the log-odds) on the validation games."""
    from sklearn.linear_model import LogisticRegression
    t = calibration_table(p, y, bins)
    fit = LogisticRegression(C=1e6).fit(_logit(p)[:, None], y)
    out = {"n": int(len(y)), "ece": float(np.sum(t["n"] * np.abs(t["mean_pred"] - t["observed"])) / t["n"].sum()),
           "max_bin_gap": float(np.max(np.abs(t["mean_pred"] - t["observed"]))),
           "calibration_intercept": float(fit.intercept_[0]), "calibration_slope": float(fit.coef_[0, 0]),
           **{k: v for k, v in metrics(p, y).items() if k != "n"}}
    if p_valid is not None:
        v = LogisticRegression(C=1e6).fit(_logit(p_valid)[:, None], y_valid)
        out["valid_calibration_slope"] = float(v.coef_[0, 0])
        out["logloss_recalibrated_on_valid"] = metrics(v.predict_proba(_logit(p)[:, None])[:, 1], y)["logloss"]
    return out


# groups of the turn model's inputs: (batch key, index into the last axis or None for the whole key)
TURN_GROUPS: Dict[str, List[tuple]] = {
    "sheets (Pokemon, items, moves, ...)": [("cat", None), ("stats", None), ("types", None)],
    "HP": [("hp", None)],
    "fainted": [("flags", 1)],
    "HP and fainted together": [("hp", None), ("flags", 1)],
    "active / revealed": [("flags", 0), ("flags", 2)],
    "terastallized": [("flags", 3)],
    "status": [("status", None)],
    "stat boosts": [("boosts", None)],
    "side conditions (Tailwind, screens, ...)": [("side", None)],
    "weather, terrain, Trick Room": [("field", None)],
}


def _within_turn_permutation(turn: np.ndarray, rng) -> np.ndarray:
    perm = np.arange(len(turn))
    for t in np.unique(turn):
        idx = np.flatnonzero(turn == t)
        perm[idx] = idx[rng.permutation(len(idx))]
    return perm


@torch.no_grad()
def turn_feature_importance(model, ds, td, rows: np.ndarray, reps: int = 3, seed: int = 0, size: int = 8192) -> pd.DataFrame:
    from .turns import turn_batch, _game_weighted_logloss
    model.eval()
    y = ds.y[td.game[rows]]
    w = 1.0 / td.n_turns[rows]
    turn = td.turn[rows]

    def run(swap=None, perm=None):
        out = []
        for i in range(0, len(rows), size):
            r = rows[i:i + size]
            b = turn_batch(ds, td, r)
            if swap:
                o = turn_batch(ds, td, rows[perm[i:i + size]])
                for key, j in swap:
                    if key == "cat":
                        b["cat"] = o["cat"]
                    elif j is None:
                        b[key] = o[key]
                    else:
                        b[key] = b[key].clone(); b[key][..., j] = o[key][..., j]
            out.append(torch.sigmoid(model(b)).numpy())
        return np.concatenate(out)

    p0 = run()
    base = _game_weighted_logloss(p0, y, w)
    early, late = turn <= 3, turn >= 6
    base_e = _game_weighted_logloss(p0[early], y[early], w[early])
    base_l = _game_weighted_logloss(p0[late], y[late], w[late])
    rng = np.random.default_rng(seed)
    recs = []
    for name, swap in TURN_GROUPS.items():
        d, de, dl = [], [], []
        for _ in range(reps):
            perm = _within_turn_permutation(turn, rng)
            p = run(swap, perm)
            d.append(_game_weighted_logloss(p, y, w) - base)
            de.append(_game_weighted_logloss(p[early], y[early], w[early]) - base_e)
            dl.append(_game_weighted_logloss(p[late], y[late], w[late]) - base_l)
        recs.append({"features": name, "logloss_increase": float(np.mean(d)), "sd_over_shuffles": float(np.std(d)),
                     "increase_turns_1_3": float(np.mean(de)), "increase_turns_6_plus": float(np.mean(dl))})
    out = pd.DataFrame(recs).sort_values("logloss_increase", ascending=False)
    out.attrs["base_logloss"] = base
    return out
