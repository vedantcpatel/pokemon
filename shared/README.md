# shared/: what both sides use

The log parser, the table builders and cleaning rules, their tests, the notebooks that describe the data,
and the shared documentation. The battle tables themselves live in `data/` at the repository root
(`data/processed/` is git-ignored and rebuilt by the steps in the main [README](../README.md)).

| folder | what it holds |
|---|---|
| `src/vgcparse/` | Log parser: tokenizer, team-sheet parser, battle parser, extraction CLI, loaders. Records only what the logs say. |
| `src/vgcdata/` | Derived data: reference tables, role classification, the shared cleaning rules and splits, CSV export, Bradley–Terry input tables. |
| `tests/` | pytest suite for the two packages, with small real-battle fixtures (`python -m pytest shared/tests`). |
| `analysis/` | `eda.qmd` (preliminary EDA over every extracted format, 2–3 min on the full data) and `data_audit.qmd` (per-format checks before modelling: team and player repetition across the split, side bias, forfeits, Elo baseline, bring and lead baselines, vocabulary). |
| `scripts/` | `get_csvs.sh`: download, parse and export one regulation as flat CSVs. |
| `docs/` | `data-inventory.md` (every extractable field with its presence rate), `bradley-terry-notes.md` and `model-notes-bradley-terry.tex` (notes on the Bradley–Terry inputs and model), `sources.docx`. |

Two packages, kept separate on purpose: `vgcparse` turns logs into tables and never interprets them;
`vgcdata` adds interpretation (roles, cleaning rules, model inputs) that can change without re-parsing.
Both are installed, together with `vgcnn`, by `pip install -e .` at the repository root.

Where the data lives (all under `data/` at the repository root):

```
data/reference/    static tables: species types and base stats, move categories, type chart (committed)
data/raw/          Showdown battle logs (git-ignored; `python -m vgcparse download`)
data/processed/    Parquet tables from `python -m vgcparse extract` (git-ignored, reproducible)
data/csv/          flat CSV exports from `python -m vgcdata csv` (git-ignored)
data/bt/           Bradley–Terry input tables from `python -m vgcdata bt` (git-ignored, reproducible)
```

## Using the data

```python
from vgcparse import load_table, list_formats
battles = load_table("battles")                                   # one row per battle, all formats
mons    = load_table("pokemon", formats=["gen9vgc2025regibo3"])   # one row per (battle, side, team slot)
moves   = load_table("moves", columns=["battle_id", "turn", "species", "move", "damage_dealt", "ko"])

from vgcdata import clean_battles, assign_splits, add_roles
battles = assign_splits(clean_battles(battles))                   # shared cleaning + time/series-aware splits
mons    = add_roles(mons)                                          # physical / special / mixed / support + tags
```

```r
battles <- arrow::read_parquet("data/processed/gen9vgc2025regi/battles.parquet")   # or nanoparquet::read_parquet
```

**Just want CSVs?** `bash shared/scripts/get_csvs.sh 2026regf` downloads the regulation's logs, parses them and
writes `data/csv/2026regf/{games,pokemon,players}.csv` with a README listing every column: one row per
game with both team sheets side by side (`p1_1_species … p2_6_tera_type`), one row per Pokémon per game
with what it did, one row per player per game. The games and the `split` column are exactly what the
models use. `TURNS=1` adds the turn-by-turn table, `GZIP=1` writes `.csv.gz`; `python -m vgcdata csv
--regulation 2026regf` does the export step alone when the Parquet files are already there.

Other CLI commands: `python -m vgcparse count "data/raw/*.json"` (battles per file, streams),
`python -m vgcparse show data/raw/logs_gen9vgc2023regd.json --table pokemon` (one parsed battle),
`python -m vgcdata roles --formats gen9vgc2024regg` (role-label sanity table).
Notes for the BT side: `shared/docs/bradley-terry-notes.md`. Every extractable field with its presence
rate: `shared/docs/data-inventory.md`.

Bradley–Terry input tables (optional; the current `bt/model/model.qmd` reads `data/processed/` directly):

```bash
python -m vgcdata bt --unit species      --team sheet   --out data/bt/species_sheet
python -m vgcdata bt --unit species_role --team sheet   --out data/bt/species_role_sheet
python -m vgcdata bt --unit species      --team brought --out data/bt/species_brought
```

## What the parser extracts

One Parquet file per table per format under `data/processed/<format_id>/`:

| table      | one row per                     | highlights                                                                                                                                                      |
|------------|---------------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `battles`  | battle                          | format, Bo3 series id + game number, rated kind (ladder / tournament / unrated), rules, timestamps, turn count, winner, result type (ko / forfeit / timeout / tie), Pokémon brought and alive at the end |
| `players`  | battle × side                   | name, Elo before/after (ladder games only), won, team-preview order, lead slots, brought slots, protects, tera turn, damage totals, KOs, forfeited / timed out    |
| `pokemon`  | battle × side × team slot (12)  | full open team sheet (species, item, ability, 4 moves, tera type, gender, level), preview species, nickname, brought / lead / order, terastallized + turn, fainted + turn, turns active, moves actually used, damage dealt / taken, KOs, boosts, statuses, item consumed, ability activations, Paradox boosted stat, volatiles, won |
| `moves`    | move attempt or `cant`          | turn, execution order within the turn (speed-order signal), move priority, target(s), spread, damage, KO, crit / SE / resisted / immune / protected / missed / failed, pivot / protect / redirect flags |
| `switches` | switch-in                       | lead / voluntary / pivot (U-turn…) / eject / drag / replace-fainted, what came out, HP on entry                                                                   |
| `turns`    | battle × turn (state at start)  | weather, terrain, Trick Room, Gravity, side conditions (Tailwind, screens, hazards), each active slot's species / HP / status / tera / boosts, alive + unrevealed counts, timestamp |
| `events`   | protocol line (optional, large) | tag + first four args + kwargs JSON, for anything the other tables do not cover                                                                                  |
| `warnings` | parser warning                  | anything unexpected (should be ~empty)                                                                                                                          |

Fields that are always present under Open Team Sheets: species, item, ability, moves, tera type, level, gender.
Fields never present (Showdown hides them under OTS): nature, EVs, IVs, nickname on the sheet.
Nicknames, shininess and actual tera use are only observed for Pokémon that were brought.

## Data

`cameronangliss/vgc-battle-logs-sv` (MIT): 936,352 Gen-9 VGC doubles battles, Regulation D (2023) to
Regulation I (2026), Bo1 and Bo3 ladders plus tournament rooms, all with Open Team Sheets, scraped
from the Showdown replay database for the VGC-Bench paper (Angliss et al., AAMAS 2026).
Rated ladder games carry each player's Elo; tournament/unrated games do not.

## Shared cleaning rules

`vgcdata.clean.clean_battles` drops games with game-changing extra rules (Inverse Mod, Scalemons…),
ties and timeouts; keeps forfeits flagged. `assign_splits` gives time-ordered train/valid/test splits
per format that never separate games of one Bo3 series. Both projects use these so the samples match.
