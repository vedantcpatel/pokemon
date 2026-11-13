"""Flat CSV exports of one regulation, for people who would rather not deal with Parquet.

    python -m vgcdata csv --regulation 2026regf --out data/csv            # games, pokemon, players
    python -m vgcdata csv --regulation 2026regf --out data/csv --turns    # + the turn-by-turn table
    python -m vgcdata csv --regulation 2026regf --out data/csv --gzip     # .csv.gz (about a quarter the size)

Writes ``<out>/<regulation>/games.csv``, ``pokemon.csv``, ``players.csv`` (and ``turns.csv``) plus a
``README.md`` that lists every column.  The Bo1 and Bo3 files of the regulation are pooled, the games
are the ones the models use (``clean_battles``: no non-standard rules, ties, timeouts or games without
a winner) and the ``split`` column is the models' time-ordered train / valid / test split
(``assign_splits``), so anything fitted on these CSVs is comparable with the notebooks.
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from vgcparse import list_formats, load_table

from .clean import assign_splits, clean_battles

SHEET = ["species", "item", "ability", "move1", "move2", "move3", "move4", "tera_type"]

POKEMON_COLUMNS = ["battle_id", "side", "member_slot", "species", "base_species", "item", "ability",
                   "move1", "move2", "move3", "move4", "tera_type", "level", "gender",
                   "brought", "brought_order", "lead", "terastallized", "tera_turn", "fainted", "faint_turn",
                   "final_hp", "turns_active", "switch_ins", "n_move_attempts", "moves_used", "protects",
                   "damage_dealt", "damage_taken_direct", "damage_taken_indirect", "healing_received", "kos",
                   "statuses_received", "item_ended", "won"]

PLAYER_COLUMNS = ["battle_id", "side", "name", "rating_before", "rating_after", "won", "n_brought", "n_fainted",
                  "lead_slots", "brought_slots", "n_switch_actions", "n_move_actions", "n_protects",
                  "n_terastallized", "tera_turn", "total_damage_dealt", "total_damage_taken", "kos", "forfeited"]

GAME_COLUMNS = ["battle_id", "format_id", "rated_kind", "series_id", "game_number", "played_at", "n_turns",
                "duration_s", "result_type", "winner_side", "split"]

DESCRIPTIONS: Dict[str, str] = {
    "battle_id": "Showdown replay id (format-number); joins every table",
    "format_id": "gen9vgc<reg> (Bo1 ladder / tournament rooms) or gen9vgc<reg>bo3 (Bo3 ladder)",
    "rated_kind": "ladder (rated, Elo present), tournament (room tournament) or unrated",
    "series_id": "Bo3 series id (blank for single games); games of a series share a split",
    "game_number": "game within the Bo3 series (1-3)",
    "played_at": "start of the battle, UTC",
    "n_turns": "turns played",
    "duration_s": "seconds from the start of the battle to its end",
    "result_type": "ko (one side out of Pokémon) or forfeit",
    "winner_side": "p1 or p2",
    "split": "train / valid / test: the models' time-ordered split (earliest 80 % train, next 10 % valid, latest 10 % test)",
    "p1_name / p2_name": "player names as shown on Showdown",
    "p1_elo / p2_elo": "ladder Elo before the game (blank for tournament and unrated games)",
    "p1_lead_slots / p2_lead_slots": "team slots (1-6) of the two Pokémon that led, in order, pipe-separated",
    "p1_brought_slots / p2_brought_slots": "team slots of the Pokémon seen in the game, in the order they appeared (a brought Pokémon that was never sent out is not listed, see the README)",
    "p<side>_<slot>_<field>": "the open team sheet of Pokémon <slot> (1-6) on side <side>: species, item, ability, move1-move4, tera_type",
    "side": "p1 or p2",
    "member_slot": "position on the team sheet, 1-6",
    "species": "species as shown on the sheet (with form, e.g. Urshifu-Rapid-Strike)",
    "base_species": "species without the form",
    "item": "held item", "ability": "ability", "tera_type": "tera type on the sheet",
    "move1": "first move on the sheet", "move2": "second move", "move3": "third move", "move4": "fourth move",
    "level": "level (50 under VGC rules)", "gender": "M, F or blank",
    "brought": "appeared in the game (brought and seen; a brought Pokémon never sent out shows false)",
    "brought_order": "order in which it first appeared (1-4)",
    "lead": "one of the two leads",
    "terastallized": "terastallized during the game", "tera_turn": "turn it terastallized",
    "fainted": "fainted", "faint_turn": "turn it fainted", "final_hp": "HP % at the end (blank if never seen)",
    "turns_active": "turns on the field", "switch_ins": "times it was sent out",
    "n_move_attempts": "move attempts (including those that failed)",
    "moves_used": "moves it actually used, pipe-separated", "protects": "Protect / Detect uses",
    "damage_dealt": "total % HP damage it dealt", "damage_taken_direct": "% HP taken from attacks",
    "damage_taken_indirect": "% HP taken from weather, hazards, status, recoil",
    "healing_received": "% HP healed", "kos": "knock-outs it scored",
    "statuses_received": "status conditions it received, pipe-separated",
    "item_ended": "how its item ended (consumed, knocked off, …; blank if kept)",
    "won": "its side won",
    "name": "player name", "rating_before": "ladder Elo before the game", "rating_after": "ladder Elo after",
    "n_brought": "Pokémon seen", "n_fainted": "Pokémon that fainted",
    "lead_slots": "team slots of the two leads, pipe-separated", "brought_slots": "team slots of the Pokémon seen, in order of appearance",
    "n_switch_actions": "switch actions", "n_move_actions": "move actions", "n_protects": "Protect / Detect uses",
    "n_terastallized": "Pokémon terastallized (0 or 1)", "total_damage_dealt": "% HP damage dealt by the side",
    "total_damage_taken": "% HP damage taken by the side", "forfeited": "this player forfeited",
    "turn": "turn number (the state is at the start of the turn)", "turn_ts": "Unix time of the turn",
    "weather": "weather in effect", "terrain": "terrain in effect", "trick_room": "Trick Room up", "gravity": "Gravity up",
    "p<side>_tailwind": "that side's Tailwind up", "p<side>_side_conditions": "that side's screens, hazards, …, pipe-separated",
    "p<side>_alive": "Pokémon of that side still alive", "p<side>_unrevealed": "brought Pokémon of that side not seen yet",
    "p<side><a|b>_slot": "team slot of the Pokémon in field position a or b", "p<side><a|b>_species": "its species",
    "p<side><a|b>_hp": "its HP %", "p<side><a|b>_status": "its status condition", "p<side><a|b>_tera": "its tera type if terastallized",
    "p<side><a|b>_boosts": "its stat stages as JSON",
}


def _join(x) -> str:
    if x is None or isinstance(x, float):
        return ""
    return "|".join(str(v) for v in list(x))


def _formats_for(regulation: str, processed: Optional[Path]) -> List[str]:
    fmts = [f for f in list_formats(processed) if f.endswith(regulation) or f.endswith(regulation + "bo3")]
    if not fmts:
        raise FileNotFoundError(f"no extracted format matches regulation {regulation!r} "
                                f"(run `python -m vgcparse download --only {regulation} {regulation}bo3` and "
                                f"`python -m vgcparse extract \"data/raw/*.json\" --out data/processed` first)")
    return fmts


def export_csv(regulation: str, out: Path, processed: Optional[Path] = None, turns: bool = False,
               gzip: bool = False) -> Dict[str, object]:
    out = Path(out) / regulation
    out.mkdir(parents=True, exist_ok=True)
    suffix = ".csv.gz" if gzip else ".csv"
    fmts = _formats_for(regulation, processed)

    battles = load_table("battles", formats=fmts, processed_dir=processed)
    n_raw = len(battles)
    battles, report = clean_battles(battles)
    battles = assign_splits(battles)
    battles["played_at"] = battles["battle_start_ts"].map(
        lambda t: datetime.fromtimestamp(int(t), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
    keep = set(battles["battle_id"])

    players = load_table("players", formats=fmts, processed_dir=processed, columns=PLAYER_COLUMNS)
    players = players[players["battle_id"].isin(keep)].copy()
    for c in ("lead_slots", "brought_slots"):
        players[c] = players[c].map(_join)

    mons = load_table("pokemon", formats=fmts, processed_dir=processed, columns=POKEMON_COLUMNS)
    mons = mons[mons["battle_id"].isin(keep)].copy()
    for c in ("moves_used", "statuses_received"):
        mons[c] = mons[c].map(_join)
    mons = mons.sort_values(["battle_id", "side", "member_slot"])

    # one row per game: metadata, the two players, both sheets side by side
    games = battles[GAME_COLUMNS].copy()
    pl = players.set_index(["battle_id", "side"])
    for side in ("p1", "p2"):
        p = pl.xs(side, level="side")
        games[f"{side}_name"] = games["battle_id"].map(p["name"])
        games[f"{side}_elo"] = games["battle_id"].map(p["rating_before"])
        games[f"{side}_lead_slots"] = games["battle_id"].map(p["lead_slots"])
        games[f"{side}_brought_slots"] = games["battle_id"].map(p["brought_slots"])
    wide = mons[mons["member_slot"].between(1, 6)].pivot(index="battle_id", columns=["side", "member_slot"], values=SHEET)
    for side in ("p1", "p2"):
        for slot in range(1, 7):
            for f in SHEET:
                col = (f, side, slot)
                games[f"{side}_{slot}_{f}"] = games["battle_id"].map(wide[col]) if col in wide.columns else ""

    games.to_csv(out / f"games{suffix}", index=False)
    mons.to_csv(out / f"pokemon{suffix}", index=False)
    players.to_csv(out / f"players{suffix}", index=False)
    files = {"games": len(games), "pokemon": len(mons), "players": len(players)}
    if turns:
        t = load_table("turns", formats=fmts, processed_dir=processed)
        t = t[t["battle_id"].isin(keep)].copy()
        for c in ("pseudo_weather", "p1_side_conditions", "p2_side_conditions"):
            t[c] = t[c].map(_join)
        t.to_csv(out / f"turns{suffix}", index=False)
        files["turns"] = len(t)

    (out / "README.md").write_text(_readme(regulation, fmts, n_raw, report, games, mons, players, files, suffix, turns),
                                   encoding="utf-8")
    return {"regulation": regulation, "formats": fmts, "out": out, "n_raw": n_raw, "cleaning": report, "rows": files}


def _readme(regulation, fmts, n_raw, report, games, mons, players, files, suffix, turns) -> str:
    def table(cols) -> str:
        rows = []
        for c in cols:
            d = DESCRIPTIONS.get(c)
            if d is None and c.startswith(("p1_", "p2_")):
                d = DESCRIPTIONS.get(f"p1_{c[3:]} / p2_{c[3:]}")
            rows.append(f"| `{c}` | {d or ''} |")
        return "| column | meaning |\n|---|---|\n" + "\n".join(rows)

    game_cols = [c for c in games.columns if not (c[:3] in ("p1_", "p2_") and c[3:4].isdigit())]
    dropped = ", ".join(f"{k[8:].replace('_', ' ')} {v:,}" for k, v in report.items() if k.startswith("dropped_") and v)
    lines = [
        f"# {regulation}: flat CSV export",
        "",
        f"Pooled from `{'`, `'.join(fmts)}` ({n_raw:,} games parsed). Kept {report['kept']:,} games, the ones the",
        f"models use: dropped {dropped or 'nothing'}. Forfeits are kept and flagged in `result_type`.",
        f"`split` is the time-ordered split of the notebooks (per format; Bo3 series stay together).",
        "",
        "Showdown reveals a brought Pokémon only when it is sent out, so `brought` means *seen*; a side that",
        "wins quickly often shows only 2-3 brought Pokémon. Do not use the number brought as a predictor: it",
        "leaks the result (see the results notebook's data section).",
        "",
        f"## games{suffix} ({files['games']:,} rows, one per game)",
        "",
        "Metadata, both players, and both open team sheets side by side: `p<side>_<slot>_<field>` for side",
        "p1 / p2, slot 1-6 and field species, item, ability, move1-move4, tera_type (12 × 8 = 96 columns).",
        "",
        table(game_cols + ["p<side>_<slot>_<field>"]),
        "",
        f"## pokemon{suffix} ({files['pokemon']:,} rows, one per game × side × team slot)",
        "",
        "The sheet of each Pokémon plus what it did in the game. Rows for Pokémon that were not brought have",
        "the sheet columns filled and the in-game columns at their defaults (false / 0 / blank).",
        "",
        table([c for c in mons.columns]),
        "",
        f"## players{suffix} ({files['players']:,} rows, one per game × side)",
        "",
        table([c for c in players.columns]),
    ]
    if turns:
        lines += ["", f"## turns{suffix} ({files['turns']:,} rows, one per game × turn)", "",
                  "The state at the start of every turn: weather, terrain, Trick Room, each side's conditions and",
                  "the two Pokémon on each side of the field (`p1a`, `p1b`, `p2a`, `p2b`).", "",
                  table(["turn", "turn_ts", "weather", "terrain", "trick_room", "gravity", "p<side>_tailwind",
                         "p<side>_side_conditions", "p<side>_alive", "p<side>_unrevealed", "p<side><a|b>_slot",
                         "p<side><a|b>_species", "p<side><a|b>_hp", "p<side><a|b>_status", "p<side><a|b>_tera",
                         "p<side><a|b>_boosts"])]
    lines += ["", "## Reading them", "", "```r",
              f'games <- readr::read_csv("games{suffix}")        # readr reads .gz directly',
              f'mons  <- readr::read_csv("pokemon{suffix}")', "```", "", "```python",
              f'games = pd.read_csv("games{suffix}")', "```", "",
              "Lists (`moves_used`, `lead_slots`, …) are pipe-separated: `strsplit(x, \"|\", fixed = TRUE)` /",
              "`x.str.split(\"|\")`.", ""]
    return "\n".join(lines)
