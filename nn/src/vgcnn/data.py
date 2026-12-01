"""Turn the parsed tables for one regulation into fixed-size integer / float arrays.

One game = two sheets of six Pokémon.  Per Pokémon: species, item, ability, four moves and tera
type as vocabulary indices (0 = rare / unknown, built on the training split with a minimum count),
plus six z-scored base stats and two type indices from ``data/reference/species.csv``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from vgcparse import load_table, list_formats
from vgcdata.clean import clean_battles, assign_splits

CAT_FIELDS = ["species", "item", "ability", "move", "tera"]
STATS = ["base_hp", "base_atk", "base_def", "base_spa", "base_spd", "base_spe"]
TYPES = ["Normal", "Fire", "Water", "Electric", "Grass", "Ice", "Fighting", "Poison", "Ground", "Flying",
         "Psychic", "Bug", "Rock", "Ghost", "Dragon", "Dark", "Steel", "Fairy", "Stellar"]
TYPE_INDEX = {t: i + 1 for i, t in enumerate(TYPES)}


@dataclass
class Dataset:
    """Arrays are indexed [game, side (0 = p1, 1 = p2), slot (0..5), ...]."""
    regulation: str
    battle_id: np.ndarray            # (N,) str
    group: np.ndarray                # (N,) str   series id, or battle id for lone games
    split: np.ndarray                # (N,) str   train / valid / test
    y: np.ndarray                    # (N,) float p1 won
    side_group: np.ndarray           # (N,) int   index of (format, rated kind) for the side term
    elo_diff: np.ndarray             # (N,) float (p1 - p2) / 400, nan where either is missing
    elo: np.ndarray                  # (N, 2) float  each player's rating before the game, nan if unrated
    cat: Dict[str, np.ndarray]       # species/item/ability/tera: (N, 2, 6) int; move: (N, 2, 6, 4) int
    stats: np.ndarray                # (N, 2, 6, 6) float
    types: np.ndarray                # (N, 2, 6, 2) int
    vocab: Dict[str, List[str]]      # index -> token (index 0 is the rare/unknown bucket)
    side_groups: List[str]
    sheet_key: np.ndarray            # (N, 2) str  sorted species ids, for seen/unseen checks
    config_key: np.ndarray           # (N, 2, 6) str  species|item|ability|moves|tera
    brought: np.ndarray              # (N, 2, 6) bool  seen in battle
    lead: np.ndarray                 # (N, 2, 6) bool  one of the two leads
    game_number: np.ndarray          # (N,) int  game within a Bo3 series (1 for Bo1)
    result: np.ndarray               # (N,) str  how the game ended: ko or forfeit

    def n(self) -> int:
        return len(self.y)

    def idx(self, split: str) -> np.ndarray:
        return np.flatnonzero(self.split == split)

    def subset(self, rows: np.ndarray) -> "Dataset":
        """A copy restricted to ``rows`` (same vocabulary)."""
        take = lambda a: a[rows]
        return Dataset(regulation=self.regulation, battle_id=take(self.battle_id), group=take(self.group),
                       split=take(self.split), y=take(self.y), side_group=take(self.side_group),
                       elo_diff=take(self.elo_diff), elo=take(self.elo), cat={k: take(v) for k, v in self.cat.items()},
                       stats=take(self.stats), types=take(self.types), vocab=self.vocab,
                       side_groups=self.side_groups, sheet_key=take(self.sheet_key),
                       config_key=take(self.config_key), brought=take(self.brought), lead=take(self.lead),
                       game_number=take(self.game_number), result=take(self.result))

    def save_vocab(self, path: Path) -> None:
        path.write_text(json.dumps({"vocab": self.vocab, "side_groups": self.side_groups}, indent=1))


def _formats_for(regulation: str, processed: Optional[Path]) -> List[str]:
    fmts = [f for f in list_formats(processed) if f.endswith(regulation) or f.endswith(regulation + "bo3")]
    if not fmts:
        raise FileNotFoundError(f"no extracted format matches regulation {regulation!r}")
    return fmts


def _vocab(values: pd.Series, min_count: int) -> Dict[str, int]:
    counts = values.value_counts()
    keep = [t for t in counts[counts >= min_count].index if t != ""]
    return {tok: i + 1 for i, tok in enumerate(sorted(keep))}


def build_dataset(regulation: str, processed: Optional[Path] = None, reference: Optional[Path] = None,
                  min_count: int = 20) -> Dataset:
    processed = Path(processed) if processed else None
    reference = Path(reference) if reference else Path(__file__).resolve().parents[3] / "data" / "reference"
    fmts = _formats_for(regulation, processed)

    battles = load_table("battles", formats=fmts, processed_dir=processed,
                         columns=["battle_id", "format_id", "rated_kind", "winner_side", "series_id",
                                  "game_number", "upload_ts", "nonstandard_rules", "tie", "result_type"])
    battles, _ = clean_battles(battles)
    battles = assign_splits(battles)
    battles["group"] = battles["series_id"].fillna(battles["battle_id"])
    battles["side_group"] = battles["format_id"] + "/" + battles["rated_kind"].fillna("unknown")
    side_groups = sorted(battles["side_group"].unique().tolist())
    battles["side_group_idx"] = battles["side_group"].map({g: i for i, g in enumerate(side_groups)})

    players = load_table("players", formats=fmts, processed_dir=processed,
                         columns=["battle_id", "side", "rating_before"])
    players["elo"] = pd.to_numeric(players["rating_before"], errors="coerce")
    elo = players.pivot(index="battle_id", columns="side", values="elo")
    battles["elo_diff"] = ((elo["p1"] - elo["p2"]) / 400.0).reindex(battles["battle_id"]).to_numpy()

    mons = load_table("pokemon", formats=fmts, processed_dir=processed,
                      columns=["battle_id", "side", "member_slot", "species_id", "item", "ability",
                               "move_ids", "tera_type", "brought", "lead"])
    mons = mons[mons["battle_id"].isin(battles["battle_id"])]
    mons["item"] = mons["item"].fillna("")
    mons["ability"] = mons["ability"].fillna("")
    mons["tera_type"] = mons["tera_type"].fillna("")
    moves = mons["move_ids"].map(lambda m: list(m)[:4] + [""] * (4 - min(len(m), 4)))
    for k in range(4):
        mons[f"move{k}"] = moves.map(lambda m: m[k])

    order = battles.set_index("battle_id")
    mons["row"] = order.index.get_indexer(mons["battle_id"])
    mons["s"] = (mons["side"] == "p2").astype(int)
    mons["k"] = mons["member_slot"].astype(int) - 1
    mons = mons[(mons["k"] >= 0) & (mons["k"] < 6)]
    mons["split"] = battles["split"].to_numpy()[mons["row"]]
    train = mons[mons["split"] == "train"]

    vocab_map = {
        "species": _vocab(train["species_id"], min_count),
        "item": _vocab(train["item"], min_count),
        "ability": _vocab(train["ability"], min_count),
        "move": _vocab(pd.concat([train[f"move{k}"] for k in range(4)]), min_count),
        "tera": _vocab(train["tera_type"], 1),
    }
    n = len(battles)
    cat = {f: np.zeros((n, 2, 6), dtype=np.int64) for f in ("species", "item", "ability", "tera")}
    cat["move"] = np.zeros((n, 2, 6, 4), dtype=np.int64)
    r, s, k = mons["row"].to_numpy(), mons["s"].to_numpy(), mons["k"].to_numpy()
    cat["species"][r, s, k] = mons["species_id"].map(vocab_map["species"]).fillna(0).astype(int).to_numpy()
    cat["item"][r, s, k] = mons["item"].map(vocab_map["item"]).fillna(0).astype(int).to_numpy()
    cat["ability"][r, s, k] = mons["ability"].map(vocab_map["ability"]).fillna(0).astype(int).to_numpy()
    cat["tera"][r, s, k] = mons["tera_type"].map(vocab_map["tera"]).fillna(0).astype(int).to_numpy()
    for j in range(4):
        cat["move"][r, s, k, j] = mons[f"move{j}"].map(vocab_map["move"]).fillna(0).astype(int).to_numpy()

    ref = pd.read_csv(reference / "species.csv").drop_duplicates("species_id").set_index("species_id")
    stat_tab = ref[STATS].astype(float)
    mu, sd = stat_tab.mean(), stat_tab.std()
    z = ((stat_tab - mu) / sd).reindex(mons["species_id"]).fillna(0.0).to_numpy()
    stats = np.zeros((n, 2, 6, 6), dtype=np.float32)
    stats[r, s, k] = z
    types = np.zeros((n, 2, 6, 2), dtype=np.int64)
    types[r, s, k, 0] = ref["type1"].reindex(mons["species_id"]).map(TYPE_INDEX).fillna(0).astype(int).to_numpy()
    types[r, s, k, 1] = ref["type2"].reindex(mons["species_id"]).map(TYPE_INDEX).fillna(0).astype(int).to_numpy()

    brought = np.zeros((n, 2, 6), dtype=bool)
    lead = np.zeros((n, 2, 6), dtype=bool)
    brought[r, s, k] = mons["brought"].fillna(False).astype(bool).to_numpy()
    lead[r, s, k] = mons["lead"].fillna(False).astype(bool).to_numpy()

    sheet_key = np.empty((n, 2), dtype=object)
    config_key = np.empty((n, 2, 6), dtype=object)
    config_key[r, s, k] = (mons["species_id"] + "|" + mons["item"] + "|" + mons["ability"] + "|"
                           + mons["move0"] + "," + mons["move1"] + "," + mons["move2"] + "," + mons["move3"]
                           + "|" + mons["tera_type"]).to_numpy()
    keys = (mons.groupby(["row", "s"])["species_id"].apply(lambda v: "|".join(sorted(v))))
    for (row, side), key in keys.items():
        sheet_key[row, side] = key

    vocab = {f: [""] + [t for t, _ in sorted(m.items(), key=lambda kv: kv[1])] for f, m in vocab_map.items()}
    return Dataset(
        regulation=regulation,
        battle_id=battles["battle_id"].to_numpy(),
        group=battles["group"].to_numpy(),
        split=battles["split"].to_numpy(),
        y=(battles["winner_side"] == "p1").to_numpy().astype(np.float32),
        side_group=battles["side_group_idx"].to_numpy(),
        elo_diff=battles["elo_diff"].to_numpy().astype(np.float32),
        elo=elo.reindex(battles["battle_id"])[["p1", "p2"]].to_numpy().astype(np.float32),
        cat=cat, stats=stats, types=types, vocab=vocab, side_groups=side_groups,
        sheet_key=sheet_key, config_key=config_key, brought=brought, lead=lead,
        game_number=pd.to_numeric(battles["game_number"], errors="coerce").fillna(1).astype(int).to_numpy(),
        result=battles["result_type"].fillna("unknown").astype(str).to_numpy(),
    )
