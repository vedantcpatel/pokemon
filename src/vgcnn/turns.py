"""Model 6: win probability from the state of the game at the start of each turn.

State of each of the twelve Pokemon at the start of turn t, rebuilt from the turn snapshots and the
team table (nothing from turn t itself or later is used):

* active (on the field now), fainted (faint turn < t), revealed (seen on the field by t, or fainted),
  terastallized (tera turn < t);
* HP: current if active, last seen if benched, 0 if fainted, 100 if not yet revealed;
* non-volatile status (last seen), stat boosts (active only).

Field: weather, terrain, Trick Room, Gravity, and each side's conditions (Tailwind, screens,
hazards).  The sheets enter through the same Pokemon encoder as the other models.

The model: each Pokemon's sheet encoding and state go through a shared layer, are summed per team,
and a head scores (my team, their team, my side conditions, their side conditions, field); the logit
is that score minus the same with the teams swapped, plus the side term — so swapping p1 and p2 flips
the prediction exactly.  Training samples two turns per game per epoch, so every game counts
equally however long it lasted; evaluation reports every turn.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from vgcparse import load_table
from .data import Dataset, _formats_for
from .model import PokemonEncoder

STATUS = {"brn": 1, "par": 2, "slp": 3, "psn": 4, "tox": 5, "frz": 6}
BOOSTS = ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]
WEATHER = {"SunnyDay": 1, "RainDance": 2, "Snowscape": 3, "Sandstorm": 4}
TERRAIN = {"grassyterrain": 1, "psychicterrain": 2, "electricterrain": 3, "mistyterrain": 4}
SIDE_CONDITIONS = ["tailwind", "reflect", "lightscreen", "auroraveil", "safeguard", "mist", "stealthrock",
                   "spikes", "toxicspikes", "stickyweb"]
POSITIONS = [("p1a", 0), ("p1b", 0), ("p2a", 1), ("p2b", 1)]


@dataclass
class TurnData:
    game: np.ndarray        # (R,) row of the game in the Dataset
    turn: np.ndarray        # (R,)
    hp: np.ndarray          # (R, 2, 6) uint8, 0-100
    status: np.ndarray      # (R, 2, 6) int8
    boosts: np.ndarray      # (R, 2, 6, 7) int8
    flags: np.ndarray       # (R, 2, 6, 4) bool: active, fainted, revealed, terastallized
    field: np.ndarray       # (R, 4) int8: weather, terrain, trick room, gravity
    side: np.ndarray        # (R, 2, 10) bool side conditions
    n_turns: np.ndarray     # (R,) turns recorded for this game

    def rows(self, ds: Dataset, split: str) -> np.ndarray:
        return np.flatnonzero(ds.split[self.game] == split)


def _boosts(s):
    if not isinstance(s, str) or not s:
        return None
    d = json.loads(s)
    return [int(d.get(k, 0)) for k in BOOSTS]


def build_turns(ds: Dataset, processed=None) -> TurnData:
    fmts = _formats_for(ds.regulation, processed)
    cols = ["battle_id", "turn", "weather", "terrain", "trick_room", "gravity", "p1_side_conditions",
            "p2_side_conditions", "p1_tailwind", "p2_tailwind"]
    for pos, _ in POSITIONS:
        cols += [f"{pos}_slot", f"{pos}_hp", f"{pos}_status", f"{pos}_boosts"]
    t = load_table("turns", formats=fmts, processed_dir=processed, columns=cols)
    mons = load_table("pokemon", formats=fmts, processed_dir=processed,
                      columns=["battle_id", "side", "member_slot", "faint_turn", "tera_turn"])
    return turn_data(ds, t, mons)


def turn_data(ds: Dataset, t: pd.DataFrame, mons: pd.DataFrame) -> TurnData:
    """The turn snapshots (``turns`` table rows) and team table rows of the games in ds as arrays."""
    index = pd.Series(np.arange(ds.n()), index=ds.battle_id)
    t["game"] = index.reindex(t["battle_id"]).to_numpy()
    t = t[t["game"].notna()].copy()
    t["game"] = t["game"].astype(np.int64)
    t = t.sort_values(["game", "turn"]).reset_index(drop=True)
    R = len(t)
    game = t["game"].to_numpy(); turn = t["turn"].to_numpy().astype(np.int16)

    obs_hp = np.full((R, 2, 6), np.nan, dtype=np.float32)
    obs_st = np.full((R, 2, 6), np.nan, dtype=np.float32)
    active = np.zeros((R, 2, 6), dtype=bool)
    boosts = np.zeros((R, 2, 6, 7), dtype=np.int8)
    for pos, side in POSITIONS:
        slot = pd.to_numeric(t[f"{pos}_slot"], errors="coerce").to_numpy()
        ok = ~np.isnan(slot) & (slot >= 1) & (slot <= 6)
        r = np.flatnonzero(ok); k = slot[ok].astype(int) - 1
        active[r, side, k] = True
        obs_hp[r, side, k] = pd.to_numeric(t[f"{pos}_hp"], errors="coerce").to_numpy()[ok]
        obs_st[r, side, k] = t[f"{pos}_status"].map(STATUS).fillna(0).to_numpy()[ok]
        b = t.loc[ok, f"{pos}_boosts"].map(_boosts)
        has = b.notna().to_numpy()
        if has.any():
            boosts[r[has], side, k[has]] = np.array(b[has].tolist(), dtype=np.int8).clip(-6, 6)

    # last seen HP / status and "revealed" carry forward within a game
    g = pd.Series(game)
    last_hp = pd.DataFrame(obs_hp.reshape(R, 12)).groupby(g).ffill().to_numpy().reshape(R, 2, 6)
    last_st = pd.DataFrame(obs_st.reshape(R, 12)).groupby(g).ffill().to_numpy().reshape(R, 2, 6)
    seen = pd.DataFrame(active.reshape(R, 12).astype(np.int8)).groupby(g).cummax().to_numpy().reshape(R, 2, 6) > 0

    mons = mons.copy()
    mons["game"] = index.reindex(mons["battle_id"]).to_numpy()
    mons = mons[mons["game"].notna()]
    faint = np.full((ds.n(), 2, 6), np.inf); tera = np.full((ds.n(), 2, 6), np.inf)
    gi = mons["game"].astype(int).to_numpy(); si = (mons["side"] == "p2").astype(int).to_numpy()
    ki = mons["member_slot"].astype(int).to_numpy() - 1
    ok = (ki >= 0) & (ki < 6)
    faint[gi[ok], si[ok], ki[ok]] = pd.to_numeric(mons["faint_turn"], errors="coerce").fillna(np.inf).to_numpy()[ok]
    tera[gi[ok], si[ok], ki[ok]] = pd.to_numeric(mons["tera_turn"], errors="coerce").fillna(np.inf).to_numpy()[ok]
    fainted = faint[game] < turn[:, None, None]
    terad = tera[game] < turn[:, None, None]
    revealed = seen | fainted
    active &= ~fainted

    hp = np.where(fainted, 0, np.where(revealed, np.nan_to_num(last_hp, nan=0.0), 100.0)).clip(0, 100).astype(np.uint8)
    status = np.where(fainted | ~revealed, 0, np.nan_to_num(last_st, nan=0.0)).astype(np.int8)
    boosts[~active] = 0
    flags = np.stack([active, fainted, revealed, terad], -1)

    field = np.stack([t["weather"].map(WEATHER).fillna(0).where(t["weather"].isna() | t["weather"].isin(WEATHER), 5)
                      .to_numpy().astype(np.int8),
                      t["terrain"].map(TERRAIN).fillna(0).to_numpy().astype(np.int8),
                      t["trick_room"].fillna(False).astype(bool).to_numpy().astype(np.int8),
                      t["gravity"].fillna(False).astype(bool).to_numpy().astype(np.int8)], -1)
    side = np.zeros((R, 2, len(SIDE_CONDITIONS)), dtype=bool)
    for s, p in ((0, "p1"), (1, "p2")):
        conds = t[f"{p}_side_conditions"].map(lambda v: "," + ",".join(v) + "," if v is not None
                                               and not isinstance(v, float) else ",")
        for j, c in enumerate(SIDE_CONDITIONS):
            side[:, s, j] = conds.str.contains("," + c + ",", regex=False).to_numpy()
        side[:, s, 0] |= t[f"{p}_tailwind"].fillna(False).astype(bool).to_numpy()
    n_turns = pd.Series(turn).groupby(g).transform("size").to_numpy()
    del t, obs_hp, obs_st, last_hp, last_st, seen, mons
    import gc; gc.collect()
    return TurnData(game=game, turn=turn, hp=hp, status=status, boosts=boosts, flags=flags, field=field,
                    side=side, n_turns=n_turns)


class TurnNet(nn.Module):
    """Model 6."""

    def __init__(self, vocab_sizes: Dict[str, int], n_side_groups: int, d=64, dropout=0.1):
        super().__init__()
        self.encoder = PokemonEncoder(vocab_sizes, dropout=dropout)
        d_state = 4 + 1 + 7 + 7                                      # flags, hp, status one-hot, boosts
        self.member = nn.Sequential(nn.Linear(self.encoder.out_dim + d_state, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        d_field = 6 + 5 + 2 + 1                                      # weather, terrain, trick room / gravity, turn
        n_side = len(SIDE_CONDITIONS)
        self.head = nn.Sequential(nn.Linear(2 * d + 2 * n_side + 2 * 2 + d_field, d), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        self.side_bias = nn.Embedding(n_side_groups, 1)
        nn.init.zeros_(self.side_bias.weight)

    def team_vectors(self, b):
        h = self.encoder(b["cat"], b["stats"], b["types"])            # (B, 2, 6, e)
        st = torch.cat([b["flags"].float(), b["hp"].float().unsqueeze(-1) / 100,
                        F.one_hot(b["status"].long(), 7).float(), b["boosts"].float() / 6], -1)
        return self.member(torch.cat([h, st], -1)).sum(-2)             # (B, 2, d)

    def forward(self, b):
        t = self.team_vectors(b)
        fl = b["flags"].float()
        counts = torch.stack([fl[..., 1].sum(-1) / 4, fl[..., 2].sum(-1) / 6], -1)   # fainted, revealed per side
        field = torch.cat([F.one_hot(b["field"][:, 0].long(), 6).float(), F.one_hot(b["field"][:, 1].long(), 5).float(),
                           b["field"][:, 2:].float(), (b["turn"].float() / 10).unsqueeze(-1)], -1)
        sc = b["side"].float()
        a = self.head(torch.cat([t[:, 0], t[:, 1], sc[:, 0], sc[:, 1], counts[:, 0], counts[:, 1], field], -1))
        z = self.head(torch.cat([t[:, 1], t[:, 0], sc[:, 1], sc[:, 0], counts[:, 1], counts[:, 0], field], -1))
        return (a - z).squeeze(-1) + self.side_bias(b["side_group"]).squeeze(-1)


def turn_batch(ds: Dataset, td: TurnData, rows: np.ndarray):
    g = td.game[rows]
    return {"cat": {k: torch.from_numpy(v[g]) for k, v in ds.cat.items()},
            "stats": torch.from_numpy(ds.stats[g]), "types": torch.from_numpy(ds.types[g]),
            "side_group": torch.from_numpy(ds.side_group[g]),
            "hp": torch.from_numpy(td.hp[rows]), "status": torch.from_numpy(td.status[rows]),
            "boosts": torch.from_numpy(td.boosts[rows]), "flags": torch.from_numpy(td.flags[rows]),
            "field": torch.from_numpy(td.field[rows]), "side": torch.from_numpy(td.side[rows]),
            "turn": torch.from_numpy(td.turn[rows].astype(np.int64)),
            "y": torch.from_numpy(ds.y[g])}


@torch.no_grad()
def predict_turns(model, ds, td, rows, size=8192):
    model.eval()
    return np.concatenate([torch.sigmoid(model(turn_batch(ds, td, rows[i:i + size]))).numpy()
                           for i in range(0, len(rows), size)]) if len(rows) else np.zeros(0)


def _game_weighted_logloss(p, y, w):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(np.sum(w * -(y * np.log(p) + (1 - y) * np.log(1 - p))) / np.sum(w))


def fit_turns(ds: Dataset, td: TurnData, epochs=20, size=2048, per_game=2, lr=1e-3, weight_decay=1e-4, patience=3,
              seed=0, log=print) -> TurnNet:
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = TurnNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    tr_rows = td.rows(ds, "train"); va_rows = td.rows(ds, "valid")
    starts = pd.Series(tr_rows).groupby(td.game[tr_rows]).agg(["min", "size"])
    y_va = ds.y[td.game[va_rows]]; w_va = 1.0 / td.n_turns[va_rows]
    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        t0 = time.time(); model.train()
        pick = np.concatenate([starts["min"].to_numpy() + (rng.random(len(starts)) * starts["size"].to_numpy()).astype(int)
                               for _ in range(per_game)])
        pick = rng.permutation(pick); tot = 0.0
        for i in range(0, len(pick), size):
            b = turn_batch(ds, td, pick[i:i + size])
            loss = F.binary_cross_entropy_with_logits(model(b), b["y"])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b["y"])
        v = _game_weighted_logloss(predict_turns(model, ds, td, va_rows), y_va, w_va)
        log(f"turn model epoch {ep + 1:2d}  train {tot / len(pick):.4f}  valid (game-weighted) {v:.4f}  ({time.time() - t0:.0f}s)")
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    return model


def heuristic(td: TurnData, rows: np.ndarray) -> np.ndarray:
    """P(p1 wins) from 'more Pokemon left wins, then more HP on the field': 1, 0 or 0.5."""
    left = 4 - td.flags[rows, :, :, 1].sum(-1)
    hp_active = (td.hp[rows] * td.flags[rows, :, :, 0]).sum(-1).astype(float)
    d = left[:, 0] - left[:, 1]; h = hp_active[:, 0] - hp_active[:, 1]
    return np.where(d > 0, 1.0, np.where(d < 0, 0.0, np.where(h > 0, 1.0, np.where(h < 0, 0.0, 0.5))))
