"""Set recommender: which configuration of each species does model 1 rate highest?

For every species with enough team slots, three sets are compared:
* the most-used configuration,
* the best-rated configuration that was actually played at least ``min_config_slots`` times,
* the best configuration found by coordinate ascent over item, ability, tera type and the four
  moves, using only options seen on that species at least ``min_option_slots`` times.

The searched set can be one nobody played; the model is extrapolating there, so it is reported next
to the best observed set rather than instead of it.
"""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

from .data import Dataset
from .model import AdditiveRatingNet
from .train import _rate_all


def _parse(config: str) -> Tuple[str, str, str, Tuple[str, ...], str]:
    species, item, ability, moves, tera = config.split("|")
    return species, item, ability, tuple(moves.split(",")), tera


def _join(species, item, ability, moves, tera) -> str:
    return "|".join([species, item, ability, ",".join(moves), tera])


class _Scorer:
    def __init__(self, model: AdditiveRatingNet, ds: Dataset):
        self.model = model.eval()
        self.index = {f: {t: i for i, t in enumerate(v)} for f, v in ds.vocab.items()}
        f, _ = _rate_all(model, ds)
        self.centre = float(f.mean())
        # base stats and types are fixed per species: take them from any slot of that species
        keys = ds.config_key.reshape(-1)
        species = np.array([k.split("|")[0] for k in keys])
        first = pd.Series(np.arange(len(keys))).groupby(species).first()
        stats = ds.stats.reshape(-1, 6); types = ds.types.reshape(-1, 2)
        self.stats = {s: stats[i] for s, i in first.items()}
        self.types = {s: types[i] for s, i in first.items()}

    @torch.no_grad()
    def __call__(self, configs: List[str]) -> np.ndarray:
        parsed = [_parse(c) for c in configs]
        ix = lambda f, t: self.index[f].get(t, 0)
        cat = {"species": torch.tensor([ix("species", p[0]) for p in parsed]),
               "item": torch.tensor([ix("item", p[1]) for p in parsed]),
               "ability": torch.tensor([ix("ability", p[2]) for p in parsed]),
               "move": torch.tensor([[ix("move", m) for m in (list(p[3]) + [""] * 4)[:4]] for p in parsed]),
               "tera": torch.tensor([ix("tera", p[4]) for p in parsed])}
        stats = torch.from_numpy(np.stack([self.stats[p[0]] for p in parsed]))
        types = torch.from_numpy(np.stack([self.types[p[0]] for p in parsed]))
        return self.model.pokemon_rating(cat, stats, types).numpy() - self.centre


def recommend_sets(model: AdditiveRatingNet, ds: Dataset, min_species_slots=2000, min_config_slots=30,
                   min_option_slots=20, rounds=4) -> pd.DataFrame:
    score = _Scorer(model, ds)
    counts = Counter(ds.config_key.reshape(-1))
    by_species: Dict[str, Counter] = {}
    for cfg, n in counts.items():
        by_species.setdefault(cfg.split("|")[0], Counter())[cfg] = n
    rows = []
    for species, cfgs in by_species.items():
        slots = sum(cfgs.values())
        if slots < min_species_slots:
            continue
        options = {"item": Counter(), "ability": Counter(), "tera": Counter(), "move": Counter()}
        for cfg, n in cfgs.items():
            _, item, ability, moves, tera = _parse(cfg)
            options["item"][item] += n; options["ability"][ability] += n; options["tera"][tera] += n
            for m in moves:
                options["move"][m] += n
        allowed = {k: [t for t, n in c.items() if n >= min_option_slots and t != ""] for k, c in options.items()}

        most_used, n_most = cfgs.most_common(1)[0]
        played = [c for c, n in cfgs.items() if n >= min_config_slots]
        played_scores = score(played)
        best_played = played[int(np.argmax(played_scores))]

        cur = list(_parse(most_used)); cur[3] = list(cur[3])
        cur_score = float(score([_join(*cur[:3], cur[3], cur[4])])[0])
        for _ in range(rounds):
            improved = False
            for field in ("item", "ability", "tera", 0, 1, 2, 3):
                if isinstance(field, int):
                    others = set(cur[3][:field] + cur[3][field + 1:])
                    cands = [m for m in allowed["move"] if m not in others]
                    trial = [_join(cur[0], cur[1], cur[2], cur[3][:field] + [m] + cur[3][field + 1:], cur[4]) for m in cands]
                else:
                    pos = {"item": 1, "ability": 2, "tera": 4}[field]
                    cands = allowed[field]
                    trial = []
                    for t in cands:
                        c = list(cur); c[pos] = t
                        trial.append(_join(c[0], c[1], c[2], c[3], c[4]))
                if not trial:
                    continue
                sc = score(trial)
                j = int(np.argmax(sc))
                if sc[j] > cur_score + 1e-6:
                    p = _parse(trial[j]); cur = [p[0], p[1], p[2], list(p[3]), p[4]]
                    cur_score = float(sc[j]); improved = True
            if not improved:
                break
        searched = _join(cur[0], cur[1], cur[2], sorted(cur[3]), cur[4])
        searched_played = sum(n for c, n in cfgs.items()
                              if _parse(c)[:3] == _parse(searched)[:3] and _parse(c)[4] == _parse(searched)[4]
                              and sorted(_parse(c)[3]) == sorted(_parse(searched)[3]))
        rows.append({
            "species_id": species, "slots": slots, "n_configs": len(cfgs),
            "most_used": most_used, "most_used_slots": n_most,
            "most_used_rating": float(score([most_used])[0]),
            "best_played": best_played, "best_played_slots": cfgs[best_played],
            "best_played_rating": float(played_scores.max()),
            "searched": searched, "searched_slots": searched_played, "searched_rating": cur_score,
        })
    out = pd.DataFrame(rows)
    out["gain_best_played"] = out["best_played_rating"] - out["most_used_rating"]
    out["gain_searched"] = out["searched_rating"] - out["most_used_rating"]
    return out.sort_values("slots", ascending=False)
