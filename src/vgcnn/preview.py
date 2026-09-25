"""Model 4 (post-preview outcome) and the team-preview decision analysis.

Two variants:
* ``leads``: status = lead or not; leads are always revealed, so every game is used.
* ``full``: status = lead / brought / benched; only games where both players' four were revealed
  (a game that ends early hides part of the bring, so the full status is unknown there).

Each is compared with model 1 on exactly the same test games.  With the full variant, every
player's actual choice is scored against (a) the choice model 3 thinks is most likely for that
matchup and (b) the best choice under model 4 given what the opponent actually did.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict

import numpy as np
import pandas as pd
import torch

from .data import Dataset
from .model import PreviewNet
from .train import train_binary, batch, evaluate, paired_difference, predict

# the 90 legal (bring 4, lead 2 of those 4) choices as status vectors over the six slots
CHOICES = np.array([[2 if i in lead else 1 if i in bring else 0 for i in range(6)]
                    for bring in combinations(range(6), 4) for lead in combinations(bring, 2)], dtype=np.int64)
BRING_OF = [tuple(np.flatnonzero(c > 0)) for c in CHOICES]
LEAD_OF = [tuple(np.flatnonzero(c == 2)) for c in CHOICES]


def full_rows(ds: Dataset) -> np.ndarray:
    """Games where both players' four brought Pokemon were revealed and both leads are known."""
    ok = (ds.brought.sum(-1) == 4).all(1) & (ds.lead.sum(-1) == 2).all(1)
    return np.flatnonzero(ok)


def fit_preview(ds: Dataset, leads_only: bool, seed=0, epochs=30, log=print, **kw) -> PreviewNet:
    torch.manual_seed(seed)
    model = PreviewNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups), leads_only=leads_only)
    return train_binary(model, ds, epochs=epochs, seed=seed, log=log, tag="leads " if leads_only else "full ", **kw)


@torch.no_grad()
def status_scores(model: PreviewNet, ds: Dataset, rows: np.ndarray, size=4096) -> np.ndarray:
    """f(p, status) for status 0, 1, 2 for every Pokemon: (n, 2, 6, 3)."""
    model.eval()
    out = np.empty((len(rows), 2, 6, 3), dtype=np.float32)
    for i in range(0, len(rows), size):
        b = batch(ds, rows[i:i + size])
        for st in range(3):
            out[i:i + size, ..., st] = model.rating_with_status(
                b["cat"], b["stats"], b["types"], torch.full_like(b["status"], st)).numpy()
    return out


@torch.no_grad()
def decision_analysis(m4: PreviewNet, bringlead, ds: Dataset, rows: np.ndarray) -> pd.DataFrame:
    """One row per (game, side): P(win) with the actual choice, with model 3's most likely choice,
    and with the best choice under model 4 given the opponent's actual choice."""
    from .bringlead import predict_sets, BRING_INDEX, LEAD_INDEX
    F = status_scores(m4, ds, rows)                                   # (n, 2, 6, 3)
    st = batch(ds, rows)["status"].numpy()                            # (n, 2, 6)
    off = m4.offset(batch(ds, rows)).numpy()                          # (n,)  logit offset for p1
    team = lambda f, s: np.take_along_axis(f, s[..., None], -1)[..., 0].sum(-1)
    s_actual = team(F, st)                                            # (n, 2)
    # all 90 choices for each side: (n, 2, 90)
    opts = np.stack([team(F, np.broadcast_to(c, st.shape)) for c in CHOICES], -1)
    g = np.repeat(np.arange(len(rows)), 2); side = np.tile([0, 1], len(rows))
    pb, pl = predict_sets(bringlead, ds, rows[g], side)               # (2n, 15) each
    joint = np.log(pb[:, [BRING_INDEX[b] for b in BRING_OF]] + 1e-9) + np.log(pl[:, [LEAD_INDEX[l] for l in LEAD_OF]] + 1e-9)
    m3_choice = joint.argmax(1).reshape(len(rows), 2)
    sig = lambda x: 1 / (1 + np.exp(-x))
    idx = np.arange(len(rows))
    recs = []
    for s in (0, 1):
        o = 1 - s
        # P(side s wins) = sigmoid(own strength - opponent strength +/- the p1 offset)
        logit = lambda mine: mine - s_actual[:, o] + (off if s == 0 else -off)
        recs.append(pd.DataFrame({
            "row": rows, "side": s,
            "p_actual": sig(logit(s_actual[:, s])),
            "p_model3": sig(logit(opts[idx, s, m3_choice[:, s]])),
            "p_best": sig(logit(opts[:, s].max(-1))),
            "same_as_model3": (CHOICES[m3_choice[:, s]] == st[:, s]).all(-1),
            "elo": ds.elo[rows, s],
            "won": ds.y[rows] if s == 0 else 1 - ds.y[rows]}))
    return pd.concat(recs, ignore_index=True)


@torch.no_grad()
def species_status_table(m4: PreviewNet, ds: Dataset, rows: np.ndarray) -> pd.DataFrame:
    """Per species: average rating when led, when brought but not led, and when benched, each relative
    to the average Pokemon in that status (log-odds)."""
    F = status_scores(m4, ds, rows)
    sp = np.array(ds.vocab["species"])[ds.cat["species"][rows]]
    df = pd.DataFrame({"species_id": sp.ravel(), "bench": F[..., 0].ravel(), "brought": F[..., 1].ravel(),
                       "lead": F[..., 2].ravel()})
    df = df[df["species_id"] != ""]
    # every team has two of each status, so a constant per status cancels between the teams: only
    # differences between Pokemon within a status are identified.  Centre each on the average slot.
    for c in ("bench", "brought", "lead"):
        df[c] = df[c] - df[c].mean()
    out = df.groupby("species_id").agg(slots=("lead", "size"), lead=("lead", "mean"), brought=("brought", "mean"),
                                       bench=("bench", "mean"))
    out["lead_minus_bench"] = out["lead"] - out["bench"]
    out["brought_minus_bench"] = out["brought"] - out["bench"]
    return out.sort_values("slots", ascending=False)
