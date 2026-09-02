#!/usr/bin/env python3
"""
Parse Pokémon Showdown VGC logs into a clean match-level dataset.

Input (fixed):  data/raw/logs_gen9vgc2025regibo3.json  (dict: battle_id -> [timestamp, log parts...])
Output (fixed): vgc_matches.csv with columns:
    teamA           (semicolon-separated species brought by p1)
    teamB           (semicolon-separated species brought by p2)
    winner_side     ("A" or "B")
    winner_class    (1 if A wins, 0 if B wins)
"""

import json
from typing import Any, Dict, List, Optional
from pathlib import Path
import pandas as pd

REPO_DIR = Path(__file__).resolve().parents[2]
IN_FILE = REPO_DIR / "data" / "raw" / "logs_gen9vgc2025regibo3.json"
OUT_FILE = REPO_DIR / "data" / "legacy" / "vgc_matches.csv"

def extract_battle_lines(battle_data: Any) -> List[str]:
    """
    battle_data is usually a list: [timestamp, log_string1, log_string2, ...].
    We join all strings and split on newlines.
    """
    if isinstance(battle_data, str):
        text = battle_data
    elif isinstance(battle_data, list):
        parts = [x for x in battle_data if isinstance(x, str)]
        text = "\n".join(parts)
    else:
        text = ""
    lines = [ln.strip("\n") for ln in text.splitlines() if ln.strip("\n")]
    return lines


def normalize_species(species: str) -> str:
    """Normalize species name a bit; keep forms distinct."""
    s = species.strip()
    # species appears as "Kyogre, L50, shiny" etc. Keep only name before first comma.
    if "," in s:
        s = s.split(",")[0].strip()
    return s


def parse_single_battle(battle_data: Any) -> Optional[Dict[str, Any]]:
    """
    Extract:
        p1_name, p2_name
        teamA_used (list of up to 4 species)
        teamB_used
        winner_side ("A" or "B")
    Return None if something essential is missing.
    """
    lines = extract_battle_lines(battle_data)

    p1_name = None
    p2_name = None
    teamA_used: List[str] = []
    teamB_used: List[str] = []
    winner_name = None

    for line in lines:
        # Each line is pipe-separated: |tag|...
        parts = line.split("|")
        if len(parts) < 2:
            continue

        tag = parts[1]

        # Player names: |player|p1|Name|...
        if tag == "player" and len(parts) >= 4:
            side = parts[2]
            name = parts[3].strip()
            if side == "p1":
                p1_name = name
            elif side == "p2":
                p2_name = name
            continue

        # Switch events (who was actually brought)
        # Example: |switch|p1a: Nick|Tornadus, L50, M|100/100
        if tag == "switch" and len(parts) >= 4:
            who = parts[2]   # "p1a: Nick"
            species_raw = parts[3]
            species = normalize_species(species_raw)

            if who.startswith("p1"):
                if species not in teamA_used and len(teamA_used) < 4:
                    teamA_used.append(species)
            elif who.startswith("p2"):
                if species not in teamB_used and len(teamB_used) < 4:
                    teamB_used.append(species)
            continue

        # Winner: |win|PlayerName
        if tag == "win" and len(parts) >= 3:
            winner_name = parts[2].strip()
            continue

    # Sanity checks
    if p1_name is None or p2_name is None:
        return None
    if winner_name is None:
        return None
    if len(teamA_used) == 0 or len(teamB_used) == 0:
        return None

    if winner_name == p1_name:
        winner_side = "A"
        winner_class = 1
    elif winner_name == p2_name:
        winner_side = "B"
        winner_class = 0
    else:
        # Unknown winner name, skip this battle
        return None

    # To enforce exactly 4 mons per side, uncomment:
    # if len(teamA_used) != 4 or len(teamB_used) != 4:
    #     return None

    return {
        "teamA": ";".join(teamA_used),
        "teamB": ";".join(teamB_used),
        "winner_side": winner_side,
        "winner_class": winner_class,
    }


def parse_logs_to_dataframe(json_path: str) -> pd.DataFrame:
    """Load the logs JSON and convert to a tidy DataFrame of matches."""
    json_path = Path(json_path)
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    rows: List[Dict[str, Any]] = []
    for battle_id, battle_data in data.items():
        parsed = parse_single_battle(battle_data)
        if parsed is not None:
            # keep the original battle id so deduplication can use it
            parsed["match_id"] = battle_id
            rows.append(parsed)

    df = pd.DataFrame(rows)
    return df


def main():
    df = parse_logs_to_dataframe(IN_FILE)
    if "match_id" in df.columns:
        df = df.drop_duplicates(subset=["match_id"]).reset_index(drop=True)
        df = df.drop(columns=["match_id"])

    print(f"Parsed {len(df)} matches from {IN_FILE}.")

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)
    print(f"Saved cleaned matches to {OUT_FILE}")


if __name__ == "__main__":
    main()
