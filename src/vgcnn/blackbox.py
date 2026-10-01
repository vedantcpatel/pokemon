"""Model 7: a black-box predictor of P(player 1 wins), with no per-Pokemon rating.

Each Pokemon is embedded, the six on a team are pooled into one team vector, and an MLP maps
(team A, team B, optional player context) straight to the outcome.  Nothing in the network is a
score per Pokemon; whatever it learns about them lives in the hidden layers.  The aim is the best
possible prediction, so the inputs and the size of the network are chosen by a staged search on
the validation games:

* stage A, inputs: which parts of the team sheet (species, items, abilities and tera, moves, base
  stats and types), then player context (Elo, each player's record in earlier games, the score so
  far in a Bo3 series);
* stage B, structure: how the six Pokemon are pooled (sum, mean, self-attention over all twelve),
  whether the two team vectors are also compared directly (difference and product), and whether the
  output is forced to be antisymmetric;
* stage C, size: number of hidden layers, width, dropout and embedding size.

Player context uses only games that finished before the one being predicted.  The length of a Bo3
series is not used, because it is only known once the series is over.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from vgcparse import load_table
from .data import Dataset, _formats_for
from .train import metrics

TEAM_FIELDS = ["species", "item", "ability", "tera", "move"]
BASE_DIMS = {"species": 32, "item": 16, "ability": 16, "tera": 8, "move": 16, "type": 8}
SIDE_CTX = ["elo", "elo_missing", "log_games_before", "win_rate_before", "series_wins"]
SHARED_CTX = ["game_2", "game_3"]
CTX_GROUPS = {"elo": ["elo", "elo_missing"], "history": ["log_games_before", "win_rate_before"],
              "series": ["series_wins", "game_2", "game_3"]}


@dataclass
class Config:
    fields: List[str] = field(default_factory=lambda: list(TEAM_FIELDS))
    stats: bool = True                     # base stats and types
    context: List[str] = field(default_factory=list)   # subset of CTX_GROUPS
    pooling: str = "sum"                   # sum / mean / attention
    combine: str = "concat"                # concat / rich (adds a - b and a * b)
    antisym: bool = True
    layers: int = 2
    width: int = 128
    dropout: float = 0.1
    emb_scale: float = 1.0
    d_token: int = 64
    weight_decay: float = 1e-4

    def name(self) -> str:
        team = "+".join(self.fields) + ("+stats" if self.stats else "") if self.fields else "no team"
        ctx = ("; " + "+".join(self.context)) if self.context else ""
        return (f"{team}{ctx} | {self.pooling}, {self.combine}, {'antisym' if self.antisym else 'free'} | "
                f"{self.layers}x{self.width}, dropout {self.dropout}, emb x{self.emb_scale}"
                + (f", token {self.d_token}" if self.d_token != 64 else "")
                + (f", wd {self.weight_decay}" if self.weight_decay != 1e-4 else ""))


# ----------------------------------------------------------------------------- player context

def context_features(ds: Dataset, processed=None) -> Dict[str, np.ndarray]:
    """Per game: SIDE_CTX for each side, (N, 2, 5), and SHARED_CTX, (N, 2).  Records count only games of
    this regulation uploaded before the one being predicted; series wins count earlier games of the
    same Bo3 series."""
    fmts = _formats_for(ds.regulation, processed)
    pl = load_table("players", formats=fmts, processed_dir=processed, columns=["battle_id", "side", "name", "won"])
    bt = load_table("battles", formats=fmts, processed_dir=processed,
                    columns=["battle_id", "upload_ts", "series_id", "game_number"])
    index = pd.Series(np.arange(ds.n()), index=ds.battle_id)
    pl = pl.merge(bt, on="battle_id")
    pl["row"] = index.reindex(pl["battle_id"]).to_numpy()
    pl = pl[pl["row"].notna()].copy()
    pl["row"] = pl["row"].astype(int)
    pl["s"] = (pl["side"] == "p2").astype(int)
    pl["won"] = pl["won"].astype(float)
    pl["game_number"] = pd.to_numeric(pl["game_number"], errors="coerce").fillna(1).astype(int)
    pl = pl.sort_values(["upload_ts", "game_number", "battle_id"]).reset_index(drop=True)
    g = pl.groupby("name")
    pl["games_before"] = g.cumcount()
    pl["wins_before"] = g["won"].cumsum() - pl["won"]
    pl["series_wins"] = 0.0
    ser = pl[pl["series_id"].notna()].sort_values(["series_id", "game_number"])
    pl.loc[ser.index, "series_wins"] = ser.groupby(["series_id", "name"])["won"].cumsum() - ser["won"]

    side = np.zeros((ds.n(), 2, len(SIDE_CTX)), dtype=np.float32)
    r, s = pl["row"].to_numpy(), pl["s"].to_numpy()
    side[r, s, 2] = np.log1p(pl["games_before"].to_numpy())
    side[r, s, 3] = ((pl["wins_before"] + 2) / (pl["games_before"] + 4) - 0.5).to_numpy()
    side[r, s, 4] = pl["series_wins"].to_numpy()
    tr = ds.idx("train")
    elo = ds.elo.astype(np.float64)
    rated = elo[tr][~np.isnan(elo[tr])]
    mu, sd = (rated.mean(), rated.std()) if rated.size > 1 else (1500.0, 200.0)
    side[..., 0] = np.nan_to_num((elo - mu) / sd, nan=0.0)
    side[..., 1] = np.isnan(elo).astype(np.float32)
    shared = np.stack([ds.game_number == 2, ds.game_number == 3], -1).astype(np.float32)
    return {"side": side, "shared": shared}


def _ctx_columns(cfg: Config):
    names = [c for g in cfg.context for c in CTX_GROUPS[g]]
    return [SIDE_CTX.index(c) for c in names if c in SIDE_CTX], [SHARED_CTX.index(c) for c in names if c in SHARED_CTX]


def series_summary(ds: Dataset, processed=None) -> pd.DataFrame:
    """For games 2 and 3 of Bo3 series (all splits): how often the winner of the previous game wins again."""
    fmts = _formats_for(ds.regulation, processed)
    pl = load_table("players", formats=fmts, processed_dir=processed, columns=["battle_id", "name", "won"])
    bt = load_table("battles", formats=fmts, processed_dir=processed, columns=["battle_id", "series_id", "game_number"])
    w = pl[pl["won"].astype(bool)].merge(bt, on="battle_id")
    w = w[w["battle_id"].isin(ds.battle_id) & w["series_id"].notna()].sort_values(["series_id", "game_number"])
    w["prev_winner"] = w.groupby("series_id")["name"].shift()
    w["prev_game"] = w.groupby("series_id")["game_number"].shift()
    w = w[w["prev_winner"].notna() & (w["prev_game"] == w["game_number"] - 1) & w["game_number"].isin([2, 3])]
    w["prev_winner_wins"] = w["name"] == w["prev_winner"]
    out = w.groupby("game_number")["prev_winner_wins"].agg(["mean", "size"]).reset_index()
    out["se"] = np.sqrt(out["mean"] * (1 - out["mean"]) / out["size"])
    return out.rename(columns={"mean": "previous_winner_wins", "size": "games"})


# ----------------------------------------------------------------------------- network

class BlackBoxNet(nn.Module):
    def __init__(self, cfg: Config, vocab_sizes: Dict[str, int], n_side_groups: int):
        super().__init__()
        self.cfg = cfg
        dims = {k: max(4, int(round(v * cfg.emb_scale))) for k, v in BASE_DIMS.items()}
        self.emb = nn.ModuleDict({f: nn.Embedding(vocab_sizes[f], dims[f], padding_idx=0 if f == "move" else None)
                                  for f in cfg.fields})
        d_in = sum(dims[f] for f in cfg.fields)
        if cfg.stats:
            self.ptype = nn.Embedding(20, dims["type"], padding_idx=0)
            d_in += 2 * dims["type"] + 6
        self.has_team = d_in > 0
        d_team = 0
        if self.has_team:
            self.token = nn.Sequential(nn.Linear(d_in, cfg.d_token), nn.ReLU())
            if cfg.pooling == "attention":
                self.team_emb = nn.Embedding(2, cfg.d_token)
                layer = nn.TransformerEncoderLayer(cfg.d_token, 4, dim_feedforward=2 * cfg.d_token, dropout=cfg.dropout,
                                                   batch_first=True, norm_first=True)
                self.mixer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            d_team = cfg.d_token
        self.side_cols, self.shared_cols = _ctx_columns(cfg)
        d_side, d_shared = len(self.side_cols), len(self.shared_cols)
        d = 2 * d_team + (2 * d_team if cfg.combine == "rich" and self.has_team else 0) + 2 * d_side + d_shared
        self.side_emb = None if cfg.antisym else nn.Embedding(n_side_groups, 8)
        d += 0 if cfg.antisym else 8
        mlp, w = [], d
        for _ in range(cfg.layers):
            mlp += [nn.Linear(w, cfg.width), nn.ReLU(), nn.Dropout(cfg.dropout)]
            w = cfg.width
        mlp.append(nn.Linear(w, 1))
        self.mlp = nn.Sequential(*mlp)
        self.side_bias = nn.Embedding(n_side_groups, 1)
        nn.init.zeros_(self.side_bias.weight)

    def _tokens(self, b):
        parts = []
        for f in self.cfg.fields:
            x = b["cat"][f]
            if f == "species" and self.training:
                x = x * (torch.rand(x.shape) >= 0.1)
            e = self.emb[f](x)
            if f == "move":
                n = (x > 0).sum(-1, keepdim=True).clamp(min=1)
                e = e.sum(-2) / n
            parts.append(e)
        if self.cfg.stats:
            parts += [self.ptype(b["types"][..., 0]), self.ptype(b["types"][..., 1]), b["stats"]]
        return self.token(torch.cat(parts, -1))                         # (B, 2, 6, d)

    def teams(self, b):
        h = self._tokens(b)
        if self.cfg.pooling == "attention":
            # each team is pooled from its own point of view (its six marked "mine", the other six
            # "theirs"), so swapping the players swaps the two team vectors exactly
            B, _, _, d = h.shape
            out = []
            for me in (0, 1):
                x = torch.cat([h[:, me] + self.team_emb.weight[0], h[:, 1 - me] + self.team_emb.weight[1]], 1)
                out.append(self.mixer(x)[:, :6].mean(1))
            return torch.stack(out, 1)
        return h.sum(-2) if self.cfg.pooling == "sum" else h.mean(-2)

    def _features(self, ta, tb, ca, cb, shared, b):
        parts = []
        if ta is not None:
            parts += [ta, tb] + ([ta - tb, ta * tb] if self.cfg.combine == "rich" else [])
        if self.side_cols:
            parts += [ca, cb]
        if self.shared_cols:
            parts.append(shared)
        if self.side_emb is not None:
            parts.append(self.side_emb(b["side_group"]))
        return torch.cat(parts, -1)

    def forward(self, b):
        t = self.teams(b) if self.has_team else None
        ta, tb = (t[:, 0], t[:, 1]) if t is not None else (None, None)
        c = b["ctx"][..., self.side_cols] if self.side_cols else None
        ca, cb = (c[:, 0], c[:, 1]) if c is not None else (None, None)
        sh = b["shared"][:, self.shared_cols] if self.shared_cols else None
        z = self.mlp(self._features(ta, tb, ca, cb, sh, b)).squeeze(-1)
        if self.cfg.antisym:
            z = z - self.mlp(self._features(tb, ta, cb, ca, sh, b)).squeeze(-1)
        return z + self.side_bias(b["side_group"]).squeeze(-1)


# ----------------------------------------------------------------------------- training

def bb_batch(ds: Dataset, ctx, rows):
    return {"cat": {k: torch.from_numpy(v[rows]) for k, v in ds.cat.items()},
            "stats": torch.from_numpy(ds.stats[rows]), "types": torch.from_numpy(ds.types[rows]),
            "side_group": torch.from_numpy(ds.side_group[rows]),
            "ctx": torch.from_numpy(ctx["side"][rows]), "shared": torch.from_numpy(ctx["shared"][rows]),
            "y": torch.from_numpy(ds.y[rows])}


@torch.no_grad()
def bb_predict(model, ds, ctx, rows, size=8192):
    model.eval()
    return np.concatenate([torch.sigmoid(model(bb_batch(ds, ctx, rows[i:i + size]))).numpy()
                           for i in range(0, len(rows), size)]) if len(rows) else np.zeros(0)


def fit_blackbox(cfg: Config, ds: Dataset, ctx, seed=0, epochs=30, size=1024, lr=1e-3, patience=4, log=print, tag=""):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = BlackBoxNet(cfg, {k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
    scal = [p for n, p in model.named_parameters() if "side_bias" in n]
    rest = [p for n, p in model.named_parameters() if "side_bias" not in n]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": cfg.weight_decay},
                             {"params": scal, "weight_decay": 0.0, "lr": 10 * lr}], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr, va = ds.idx("train"), ds.idx("valid")
    best, best_state, bad, best_ep = np.inf, None, 0, 0
    for ep in range(epochs):
        t0 = time.time(); model.train(); perm = rng.permutation(tr); tot = 0.0
        for i in range(0, len(perm), size):
            b = bb_batch(ds, ctx, perm[i:i + size])
            loss = F.binary_cross_entropy_with_logits(model(b), b["y"])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b["y"])
        sched.step()
        v = metrics(bb_predict(model, ds, ctx, va), ds.y[va])["logloss"]
        log(f"{tag}epoch {ep + 1:2d}  train {tot / len(tr):.4f}  valid {v:.4f}  ({time.time() - t0:.0f}s)")
        if v < best - 1e-4:
            best, bad, best_ep = v, 0, ep + 1
            best_state = {k: x.clone() for k, x in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    model.best_valid, model.best_epoch = best, best_ep
    return model


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------------------------------------------------------------- staged search

def search(ds: Dataset, ctx, out_csv, epochs=30, log=print, seeds_confirm=(1, 2), tol=0.0005):
    """Staged search on the validation games; returns the table of every run and the two winners
    (best team-only model, best model with player context).  At each step the winner is the smallest
    network (fewest parameters) whose validation log-loss is within ``tol`` of the best: differences
    smaller than that are within seed-to-seed noise (model 1 varies by about 0.0005 across seeds)."""
    done = pd.read_csv(out_csv) if out_csv.exists() else pd.DataFrame()
    rows = done.to_dict("records")

    def run(cfg: Config, stage: str, seed=0):
        key = cfg.name()
        hit = [r for r in rows if r["config"] == key and r["seed"] == seed]
        if hit:
            return hit[0]
        t0 = time.time()
        m = fit_blackbox(cfg, ds, ctx, seed=seed, epochs=epochs, log=lambda *_: None)
        rec = {"stage": stage, "config": key, "seed": seed, "valid_logloss": m.best_valid, "best_epoch": m.best_epoch,
               "params": n_params(m), "minutes": (time.time() - t0) / 60, "json": json.dumps(asdict(cfg))}
        rows.append(rec)
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        log(f"[{stage}] {key}: valid {m.best_valid:.4f} (epoch {m.best_epoch}, {rec['params']:,} params, {rec['minutes']:.1f} min)")
        return rec

    def best_of(cands, stage):
        recs = [run(c, stage) for c in cands]
        lo = min(r["valid_logloss"] for r in recs)
        ok = [i for i, r in enumerate(recs) if r["valid_logloss"] <= lo + tol]
        return cands[min(ok, key=lambda i: (recs[i]["params"], recs[i]["valid_logloss"]))]

    # stage A: team inputs, built up one group at a time
    team_sets = [(["species"], False), (["species", "item"], False), (["species", "item", "ability", "tera"], False),
                 (["species", "item", "ability", "tera", "move"], False), (["species", "item", "ability", "tera", "move"], True),
                 (["species"], True)]
    team = best_of([Config(fields=f, stats=s) for f, s in team_sets], "A: team inputs")
    # stage B: structure, on the team-only inputs
    struct = [Config(fields=team.fields, stats=team.stats, pooling=p, combine=c, antisym=a)
              for p, c, a in [("sum", "concat", True), ("mean", "concat", True), ("attention", "concat", True),
                              ("sum", "rich", True), ("mean", "rich", True), ("sum", "concat", False)]]
    team = best_of(struct, "B: structure")
    # stage C: size
    sizes = [Config(**{**asdict(team), "layers": L, "width": W}) for L in (1, 2, 3, 4) for W in (64, 128, 256, 512)]
    team = best_of(sizes, "C: layers x width")
    regs = [Config(**{**asdict(team), "dropout": d, "weight_decay": wd}) for d, wd in
            [(0.0, 1e-4), (0.1, 1e-4), (0.3, 1e-4), (0.1, 1e-3), (0.3, 1e-3)]]
    team = best_of(regs, "C: regularisation")
    embs = [Config(**{**asdict(team), "emb_scale": e, "d_token": dt}) for e, dt in [(1.0, 64), (0.5, 32), (2.0, 128), (1.0, 128)]]
    team = best_of(embs, "C: embedding size")
    # stage D: player context on top of the best team model, plus context alone for reference
    ctx_sets = [["elo"], ["history"], ["series"], ["elo", "history"], ["elo", "series"], ["history", "series"],
                ["elo", "history", "series"]]
    run(Config(fields=[], stats=False, context=["elo", "history", "series"], layers=2, width=64), "D: context only")
    full = best_of([Config(**{**asdict(team), "context": c}) for c in ctx_sets], "D: player context")
    full_sizes = [Config(**{**asdict(full), "layers": L, "width": W}) for L, W in
                  [(team.layers, team.width), (team.layers + 1, team.width), (team.layers, 2 * team.width)]]
    full = best_of(full_sizes, "D: size with context")
    # confirm both winners with more seeds
    for cfg, stage in ((team, "E: confirm team-only"), (full, "E: confirm with context")):
        for s in seeds_confirm:
            run(cfg, stage, seed=s)
    return pd.DataFrame(rows), team, full
