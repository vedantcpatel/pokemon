#!/usr/bin/env python3
"""
Create Bradley–Terry input from vgc_matches.csv (species-only model).

Input: vgc_matches.csv with columns like
    teamA, teamB, winner_side, winner_class

Where:
    teamA, teamB = semicolon-separated species names
    winner_side  = "A" or "B" (preferred)
    or winner_class = 1 if A wins, 0 if B wins

Output: bt_input.csv with columns:
    winner          (1 if A wins, 0 if B wins)
    net_<species1>
    net_<species2>
    ...

Where:
    net_<species> = (# on team A) - (# on team B)
                   = 1 if species only on A
                   = -1 if only on B
                   = 0 otherwise

In this version, we **only keep species that appear in at least
MIN_MATCHES_PER_SPECIES matches**.
"""

import csv
from collections import Counter
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
IN_FILE = REPO_DIR / "data" / "legacy" / "vgc_matches.csv"
OUT_FILE = REPO_DIR / "data" / "legacy" / "bt_input.csv"

# minimum number of matches a species must appear in
MIN_MATCHES_PER_SPECIES = 100

def parse_team(team_str):
    """Split 'A;B;C' into ['A','B','C'], handling empty / missing gracefully."""
    if not team_str:
        return []
    return [s.strip() for s in team_str.split(";") if s.strip()]

matches = []
usage_counts = Counter()   # species -> number of matches it appears in

with open(IN_FILE, "r", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for row in reader:
        teamA = parse_team(row.get("teamA", ""))
        teamB = parse_team(row.get("teamB", ""))

        # Determine winner: prefer winner_side if present, else winner_class
        winner_side = row.get("winner_side", "").strip()
        winner_class = row.get("winner_class", "").strip()

        if winner_side in ("A", "B"):
            winner = 1 if winner_side == "A" else 0
        elif winner_class in ("0", "1"):
            winner = int(winner_class)
        else:
            # skip if no usable outcome
            continue

        # Record this match
        matches.append({
            "teamA": teamA,
            "teamB": teamB,
            "winner": winner,
        })

        # Update usage counts: we count per match, not per side
        # (if a species appears on both sides somehow, it still counts as 1 match)
        species_in_match = set(teamA + teamB)
        usage_counts.update(species_in_match)

# Decide which species to keep based on usage threshold
all_species = sorted(usage_counts.keys())
kept_species = sorted(
    s for s, n in usage_counts.items()
    if n >= MIN_MATCHES_PER_SPECIES
)

print(f"Total unique species seen: {len(all_species)}")
print(f"Species kept with >= {MIN_MATCHES_PER_SPECIES} matches: {len(kept_species)}")
print(f"Species dropped as too rare: {len(all_species) - len(kept_species)}")

# Build fieldnames only for the kept species
fieldnames = ["winner"] + [f"net_{s}" for s in kept_species]
rows_out = []

for m in matches:
    row_out = {
        "winner": m["winner"],
    }

    # initialize all nets for kept species to 0
    for s in kept_species:
        row_out[f"net_{s}"] = 0

    # count copies on each side
    countA = Counter(m["teamA"])
    countB = Counter(m["teamB"])

    # fill net features only for kept species
    for s in kept_species:
        row_out[f"net_{s}"] = countA.get(s, 0) - countB.get(s, 0)

    rows_out.append(row_out)

with open(OUT_FILE, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows_out)

print(f"Wrote {len(rows_out)} rows to {OUT_FILE}")