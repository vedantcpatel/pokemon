"""Smogon's monthly usage statistics ("chaos" files) as outside information about each Pokémon.

Only months that end before a regulation's validation games start are used, so nothing here was
computed from games the models are evaluated on.  Every table is keyed by species id
(lowercase letters and digits, as in ``pokemon.parquet``).

* usage: share of teams that carry the species
* teammates: lift = P(Y on the team | X on the team) / P(Y on a team)
* counters: Smogon's "checks and counters" -- for target X and answer Y, the share of their
  on-field meetings that ended with X knocked out or switched out, and how many meetings there were
* spreads: the most common nature and EVs for each species
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# months of Smogon statistics that finish before each regulation's validation games begin
MONTHS = {
    "2026regf": ["2025-11", "2025-12", "2026-01"],
    "2025regg": ["2024-12", "2025-01", "2025-02"],
    "2025regh": ["2025-08", "2025-09"],
    "2025regi": ["2025-04", "2025-05", "2025-06"],
}
FORMAT = {"2026regf": "gen9vgc2026regf", "2025regg": "gen9vgc2025regg", "2025regh": "gen9vgc2025regh",
          "2025regi": "gen9vgc2025regi"}


def to_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def chaos_files(regulation: str, folder: Path, cutoff: str = "1500") -> List[Path]:
    fmt = FORMAT[regulation]
    files = []
    for m in MONTHS[regulation]:
        for f in (fmt, fmt + "bo3"):
            p = Path(folder) / f"{m}_{f}-{cutoff}.json"
            if p.exists():
                files.append(p)
    if not files:
        raise FileNotFoundError(f"no Smogon statistics for {regulation} in {folder}")
    return files


def load(regulation: str, folder: Path, cutoff: str = "1500") -> Dict[str, object]:
    """Pool the chosen months (weights add across months and Bo1/Bo3) into plain tables."""
    weight = defaultdict(float)          # weighted number of teams carrying X
    mates = defaultdict(lambda: defaultdict(float))
    cc_n = defaultdict(lambda: defaultdict(float))
    cc_k = defaultdict(lambda: defaultdict(float))
    spreads = defaultdict(lambda: defaultdict(float))
    items = defaultdict(lambda: defaultdict(float))
    abilities = defaultdict(lambda: defaultdict(float))
    moves = defaultdict(lambda: defaultdict(float))
    teams = 0.0
    files = chaos_files(regulation, folder, cutoff)
    for path in files:
        d = json.loads(Path(path).read_text())
        total = 0.0
        for name, x in d["data"].items():
            s = to_id(name)
            w = float(sum(x["Abilities"].values()))
            weight[s] += w
            total += w
            for y, v in x["Teammates"].items():
                mates[s][to_id(y)] += float(v)
            for y, v in x["Checks and Counters"].items():
                n, p = float(v[0]), float(v[1])
                cc_n[s][to_id(y)] += n
                cc_k[s][to_id(y)] += n * p
            for k, v in x["Spreads"].items():
                spreads[s][k] += float(v)
            for k, v in x["Items"].items():
                items[s][k] += float(v)
            for k, v in x["Abilities"].items():
                abilities[s][k] += float(v)
            for k, v in x["Moves"].items():
                moves[s][k] += float(v)
        teams += total / 6.0
    usage = pd.Series({s: w / teams for s, w in weight.items()}, name="usage").sort_values(ascending=False)

    rows = []
    for s, ys in mates.items():
        for y, v in ys.items():
            if y in usage.index and weight[s] > 0 and usage[y] > 0:
                rows.append((s, y, (v / weight[s]) / usage[y]))
    teammates = pd.DataFrame(rows, columns=["species", "mate", "lift"])

    rows = []
    for s, ys in cc_n.items():
        for y, n in ys.items():
            if n > 0:
                rows.append((s, y, n, cc_k[s][y] / n))
    counters = pd.DataFrame(rows, columns=["target", "answer", "meetings", "p_target_out"])

    sp = []
    for s, v in spreads.items():
        k = max(v, key=v.get)
        nature, evs = k.split(":")
        sp.append((s, nature, *[int(e) for e in evs.split("/")], v[k] / sum(v.values())))
    spread = pd.DataFrame(sp, columns=["species", "nature", "hp", "atk", "def", "spa", "spd", "spe", "share"])
    return {"usage": usage, "teammates": teammates, "counters": counters, "spreads": spread.set_index("species"),
            "items": items, "abilities": abilities, "moves": moves, "files": [p.name for p in files]}
