"""Static reference data (species types / base stats, move category / type / power / priority).

Source: the Pokémon Showdown data files bundled with the ``poke-env`` package
(``pip install poke-env``), i.e. the same tables the battle simulator uses. Nothing
is fetched from the network.  ``export_reference_csvs`` writes them to
``data/reference/`` so R can use them and so the package works without poke-env
once the CSVs exist.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

REF_DIR = Path(__file__).resolve().parents[2] / "data" / "reference"
STATS = ("hp", "atk", "def", "spa", "spd", "spe")


def _to_id(s: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]", "", s.lower())


@lru_cache(maxsize=None)
def _gen9():
    from poke_env.data import GenData  # optional dependency
    return GenData.from_gen(9)


def build_species_table() -> pd.DataFrame:
    g = _gen9()
    rows = []
    for sid, d in g.pokedex.items():
        bs = d.get("baseStats", {})
        types = d.get("types", [])
        base = d.get("baseSpecies") or d.get("name")
        if _to_id(str(base)) == sid:          # base forms carry their own name
            base = d.get("name")
        rows.append({
            "species_id": sid, "species": d.get("name"), "dex_num": d.get("num"),
            "base_species": base,
            "type1": types[0] if types else None, "type2": types[1] if len(types) > 1 else None,
            **{f"base_{k}": bs.get(k) for k in STATS},
            "bst": sum(bs.get(k, 0) for k in STATS),
            "abilities": "|".join(str(v) for v in d.get("abilities", {}).values()),
            "weightkg": d.get("weightkg"),
        })
    return pd.DataFrame(rows).sort_values(["dex_num", "species_id"]).reset_index(drop=True)


def build_moves_table() -> pd.DataFrame:
    g = _gen9()
    rows = []
    for mid, d in g.moves.items():
        sec = d.get("secondary") or {}
        boosts = d.get("boosts") or {}
        rows.append({
            "move_id": mid, "move": d.get("name"), "type": d.get("type"),
            "category": d.get("category"),           # Physical / Special / Status
            "base_power": d.get("basePower"), "accuracy": d.get("accuracy") if d.get("accuracy") is not True else 101,
            "priority": d.get("priority", 0), "pp": d.get("pp"), "target": d.get("target"),
            "is_contact": bool((d.get("flags") or {}).get("contact")),
            "is_sound": bool((d.get("flags") or {}).get("sound")),
            "is_protect_family": bool(d.get("stallingMove")) or mid in ("wideguard", "quickguard"),
            "self_boosts": json.dumps(boosts) if boosts else None,
            "secondary_boosts": json.dumps(sec.get("boosts")) if sec.get("boosts") else None,
            "secondary_status": sec.get("status"),
            "sets_weather": d.get("weather"), "sets_terrain": d.get("terrain"),
            "pseudo_weather": d.get("pseudoWeather"), "side_condition": d.get("sideCondition"),
            "volatile_status": d.get("volatileStatus"), "status": d.get("status"),
            "drain": (d.get("drain") or [None])[0], "recoil": (d.get("recoil") or [None])[0],
            "heal": (d.get("heal") or [None])[0], "multihit": str(d.get("multihit")) if d.get("multihit") else None,
            "self_switch": bool(d.get("selfSwitch")),
            "is_z_or_max": mid.startswith(("max", "gmax")) or d.get("isZ") is not None,
        })
    return pd.DataFrame(rows).sort_values("move_id").reset_index(drop=True)


def export_reference_csvs(out_dir: Optional[Path] = None) -> Dict[str, Path]:
    out = Path(out_dir) if out_dir else REF_DIR
    out.mkdir(parents=True, exist_ok=True)
    sp = build_species_table(); mv = build_moves_table()
    sp = sp[sp.dex_num > 0]                    # drop CAP / Pokestar placeholders
    sp.to_csv(out / "species.csv", index=False)
    mv.to_csv(out / "moves.csv", index=False)
    (out / "type_chart.json").write_text(json.dumps(_gen9().type_chart, indent=1))
    return {"species": out / "species.csv", "moves": out / "moves.csv", "type_chart": out / "type_chart.json"}


@lru_cache(maxsize=None)
def species_table() -> pd.DataFrame:
    p = REF_DIR / "species.csv"
    return pd.read_csv(p) if p.exists() else build_species_table()


@lru_cache(maxsize=None)
def moves_table() -> pd.DataFrame:
    p = REF_DIR / "moves.csv"
    return pd.read_csv(p) if p.exists() else build_moves_table()


@lru_cache(maxsize=None)
def move_category_map() -> Dict[str, str]:
    t = moves_table()
    return dict(zip(t.move_id, t.category))


@lru_cache(maxsize=None)
def species_lookup() -> Dict[str, dict]:
    """species_id -> row dict (types, base stats).  Also keyed by base species for forms
    that are missing from the pokedex (e.g. '-Tera' battle forms)."""
    t = species_table()
    d = {r["species_id"]: r for r in t.to_dict("records")}
    return d


def lookup_species(species: str) -> Optional[dict]:
    d = species_lookup()
    sid = _to_id(species)
    if sid in d:
        return d[sid]
    # strip trailing form tokens until something matches (Ogerpon-Wellspring-Tera -> Ogerpon-Wellspring)
    parts = species.split("-")
    while len(parts) > 1:
        parts = parts[:-1]
        sid = _to_id("-".join(parts))
        if sid in d:
            return d[sid]
    return None
