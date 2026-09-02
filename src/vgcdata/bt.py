"""Build Bradley–Terry input from the parsed tables.

For every game k and unit s (a species, a species:role, or a base species) the design entry is

    x_ks = (# of s on player 1's team) − (# of s on player 2's team)  ∈ {−1, 0, +1}

and the outcome is y_k = 1 if player 1 won.  Mirror units (same on both sides) net to 0 and are
not stored.  Side p1/p2 is assigned arbitrarily by Showdown, so no side effect is needed.

Outputs (one directory per format, e.g. ``data/bt/gen9vgc2025regibo3/``):

    matches.parquet      one row per game: outcome, Elo of both players, result type, series, split …
    design_long.parquet  (battle_id, unit, x) sparse long format — build a sparse matrix from it
    design.npz           the same as a scipy CSR matrix aligned with matches.parquet rows and units.parquet
    units.parquet        unit, n_games, n_wins, raw_winrate, kept, col (column index in design.npz)
    pairs.parquet        co-occurrence counts of kept unit pairs on the same team (for interaction terms)
    _manifest.json       the options used and the cleaning report

R:

    library(arrow); library(Matrix)
    m <- read_parquet("data/bt/gen9vgc2025regibo3/matches.parquet")
    d <- read_parquet("data/bt/gen9vgc2025regibo3/design_long.parquet")
    u <- read_parquet("data/bt/gen9vgc2025regibo3/units.parquet")
    X <- sparseMatrix(i = match(d$battle_id, m$battle_id), j = match(d$unit, u$unit[u$kept]),
                      x = d$x, dims = c(nrow(m), sum(u$kept)), dimnames = list(m$battle_id, u$unit[u$kept]))
    y <- m$winner_p1
"""

from __future__ import annotations

import itertools
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from .clean import assign_splits, clean_battles
from .roles import add_roles

DEFAULT_PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
DEFAULT_OUT = Path(__file__).resolve().parents[2] / "data" / "bt"

UNIT_CHOICES = ("species", "species_role", "base_species")
TEAM_CHOICES = ("sheet", "brought")


def _load(fmts, processed: Path):
    """Load and concatenate one or more formats (pooling Bo1 + Bo3 of the same regulation)."""
    import pyarrow.parquet as pq
    B, P, K = [], [], []
    for fmt in ([fmts] if isinstance(fmts, str) else fmts):
        d = processed / fmt
        B.append(pq.read_table(d / "battles.parquet").to_pandas())
        P.append(pq.read_table(d / "players.parquet", columns=[
            "battle_id", "side", "name", "rating_before", "rating_after", "won"]).to_pandas())
        K.append(pq.read_table(d / "pokemon.parquet", columns=[
            "battle_id", "side", "member_slot", "species", "base_species", "item", "ability",
            "move_ids", "tera_type", "brought", "lead", "won"]).to_pandas())
    return (pd.concat(B, ignore_index=True), pd.concat(P, ignore_index=True), pd.concat(K, ignore_index=True))


def regulation_key(format_id: str) -> str:
    """'gen9vgc2025regibo3' -> '2025regi' (Bo1 and Bo3 share the legal Pokémon pool)."""
    return format_id.replace("gen9vgc", "").replace("bo3", "")


def build_bt_format(fmt, processed: Path = DEFAULT_PROCESSED, out: Path = DEFAULT_OUT,
                    unit: str = "species", team: str = "sheet", min_games: int = 100,
                    other_bucket: bool = True, min_rating: Optional[int] = None,
                    ladder_only: bool = False, drop_forfeits: bool = False,
                    valid_frac: float = 0.1, test_frac: float = 0.1) -> Dict[str, object]:
    if unit not in UNIT_CHOICES or team not in TEAM_CHOICES:
        raise ValueError(f"unit in {UNIT_CHOICES}, team in {TEAM_CHOICES}")
    battles, players, pokemon = _load(fmt, processed)
    name = fmt if isinstance(fmt, str) else regulation_key(fmt[0])
    battles, report = clean_battles(battles, players, min_rating=min_rating, ladder_only=ladder_only,
                                    drop_forfeits=drop_forfeits)
    battles = assign_splits(battles, valid_frac=valid_frac, test_frac=test_frac)
    keep_ids = set(battles.battle_id)
    pokemon = pokemon[pokemon.battle_id.isin(keep_ids)]
    if team == "brought":
        pokemon = pokemon[pokemon.brought]
    if unit == "species_role":
        pokemon = add_roles(pokemon)
    pokemon = pokemon.assign(unit=pokemon[unit])

    # ---- unit table: games present, wins ----
    per_game_unit = pokemon.drop_duplicates(["battle_id", "side", "unit"])
    n_games = per_game_unit.groupby("unit").battle_id.nunique()
    n_wins = per_game_unit.groupby("unit").won.apply(lambda v: int(np.asarray(v, dtype=bool).sum()))
    units = pd.DataFrame({"n_games": n_games, "n_wins": n_wins}).reset_index()
    units["n_games"] = units.n_games.astype(int); units["n_wins"] = units.n_wins.astype(int)
    units["raw_winrate"] = units.n_wins / per_game_unit.groupby("unit").size().values
    units["kept"] = units.n_games >= min_games
    units = units.sort_values(["kept", "n_games"], ascending=[False, False]).reset_index(drop=True)
    kept = units[units.kept].unit.tolist()
    if other_bucket:
        kept_cols = kept + ["OTHER"]
    else:
        kept_cols = kept
    col_index = {u: i for i, u in enumerate(kept_cols)}
    units["col"] = units.unit.map(col_index)
    if other_bucket:
        units = pd.concat([units, pd.DataFrame([{
            "unit": "OTHER", "n_games": int(units[~units.kept].n_games.sum()), "n_wins": int(units[~units.kept].n_wins.sum()),
            "raw_winrate": float(units[~units.kept].n_wins.sum() / max(1, units[~units.kept].n_games.sum())),
            "kept": True, "col": col_index["OTHER"]}])], ignore_index=True)

    # ---- design in long form ----
    mapped = pokemon.assign(unit2=pokemon.unit.where(pokemon.unit.isin(set(kept)), "OTHER" if other_bucket else None))
    mapped = mapped[mapped.unit2.notna()]
    sign = np.where(mapped.side == "p1", 1, -1)
    long = (mapped.assign(x=sign).groupby(["battle_id", "unit2"]).x.sum().reset_index()
            .rename(columns={"unit2": "unit"}))
    long = long[long.x != 0]

    # ---- matches ----
    pv = players.pivot(index="battle_id", columns="side")
    matches = battles[["battle_id", "format_id", "series_id", "series_length", "game_number", "upload_ts",
                       "rated_kind", "result_type", "n_turns", "p1_brought", "p2_brought", "split"]].copy()
    matches["date"] = pd.to_datetime(matches.upload_ts, unit="s").dt.date.astype(str)
    matches["winner_p1"] = (battles.winner_side == "p1").astype(int).values
    matches["p1_name"] = matches.battle_id.map(pv[("name", "p1")])
    matches["p2_name"] = matches.battle_id.map(pv[("name", "p2")])
    matches["elo_p1"] = pd.to_numeric(matches.battle_id.map(pv[("rating_before", "p1")]), errors="coerce")
    matches["elo_p2"] = pd.to_numeric(matches.battle_id.map(pv[("rating_before", "p2")]), errors="coerce")
    matches["elo_diff"] = matches.elo_p1 - matches.elo_p2
    matches["unit_type"] = unit
    matches["team_def"] = team
    matches = matches.reset_index(drop=True)

    # ---- sparse wide matrix aligned with matches rows ----
    row_index = {b: i for i, b in enumerate(matches.battle_id)}
    from scipy.sparse import csr_matrix
    X = csr_matrix((long.x.astype(np.int8).values,
                    (long.battle_id.map(row_index).values, long.unit.map(col_index).values)),
                   shape=(len(matches), len(kept_cols)))

    # ---- pair co-occurrence among kept units (per team) ----
    pairs: Counter = Counter(); pair_wins: Counter = Counter()
    for (b, s), g in mapped.groupby(["battle_id", "side"]):
        us = sorted(set(g.unit2) - {"OTHER"})
        w = bool(g.won.iloc[0])
        for a, c in itertools.combinations(us, 2):
            pairs[(a, c)] += 1
            if w:
                pair_wins[(a, c)] += 1
    pairs_df = pd.DataFrame([{"unit_a": a, "unit_b": c, "n_teams": n, "n_wins": pair_wins[(a, c)]}
                             for (a, c), n in pairs.items()],
                            columns=["unit_a", "unit_b", "n_teams", "n_wins"]).sort_values("n_teams", ascending=False)

    # ---- write ----
    dest = Path(out) / name
    dest.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(dest / "matches.parquet", index=False)
    long.to_parquet(dest / "design_long.parquet", index=False)
    units.to_parquet(dest / "units.parquet", index=False)
    pairs_df.to_parquet(dest / "pairs.parquet", index=False)
    from scipy.sparse import save_npz
    save_npz(dest / "design.npz", X)
    (dest / "columns.json").write_text(json.dumps(kept_cols))
    manifest = {
        "format_id": name, "source_formats": [fmt] if isinstance(fmt, str) else list(fmt), "unit": unit, "team": team, "min_games": min_games, "other_bucket": other_bucket,
        "min_rating": min_rating, "ladder_only": ladder_only, "drop_forfeits": drop_forfeits,
        "cleaning": report, "n_matches": len(matches), "n_units_kept": len(kept), "n_units_total": int((units.unit != "OTHER").sum()),
        "design_nnz": int(X.nnz), "n_pairs": len(pairs_df),
        "split_counts": matches.split.value_counts().to_dict(),
        "share_slots_in_kept_units": float(units[units.kept & (units.unit != "OTHER")].n_games.sum() / units[units.unit != "OTHER"].n_games.sum()),
    }
    (dest / "_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def build_bt(formats: Optional[Iterable[str]] = None, processed: Path = DEFAULT_PROCESSED,
             out: Path = DEFAULT_OUT, pool: bool = True, **kw) -> List[Dict[str, object]]:
    """``pool=True`` merges the Bo1 and Bo3 files of the same regulation into one dataset
    (e.g. ``2025regi`` = gen9vgc2025regi + gen9vgc2025regibo3); the Bo3 flag stays in
    ``matches.format_id`` so it can still be used as a covariate."""
    from vgcparse.load import list_formats
    fmts = list(formats) if formats else list_formats(processed)
    if not pool:
        return [build_bt_format(f, processed, out, **kw) for f in fmts]
    groups: Dict[str, List[str]] = {}
    for f in fmts:
        groups.setdefault(regulation_key(f), []).append(f)
    return [build_bt_format(fs, processed, out, **kw) for fs in groups.values()]
