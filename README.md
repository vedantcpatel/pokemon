# pokemon — statistical ranking of competitive Pokémon (VGC, Scarlet/Violet)

Duke StatSci independent study, 2026. Two linked projects on the same data:

* **Neural-network ranking / battle-outcome modelling** (Jacob You)
* **Generalized Bradley–Terry skill scores per Pokémon** (Vedant Patel)

Both consume the tables produced by the `vgcparse` package in this repo; the BT side uses a
small subset (team compositions + winner), the NN side uses the full feature set.

## Layout

```
src/vgcparse/      Log parser: tokenizer, team-sheet parser, battle parser, extraction CLI, loaders (records only what logs say)
src/vgcdata/       Derived data: reference tables, role classification, shared cleaning + splits, BT dataset builder
tests/             pytest suite (parser + derived data) with small real-battle fixtures
analysis/          Quarto notebooks: eda.qmd (shared EDA), bt.qmd (Bradley–Terry fit)
data/reference/    Static tables: species types / base stats, move categories, type chart (committed)
data/raw/          Showdown battle logs (git-ignored; `python -m vgcparse download`)
data/processed/    Parquet tables from `python -m vgcparse extract` (git-ignored, reproducible)
data/bt/           Bradley–Terry design matrices from `python -m vgcdata bt` (git-ignored, reproducible)
docs/              data-inventory.md, bradley-terry-notes.md, model notes (LaTeX), intro draft, reference PDFs
```

Two packages, kept separate on purpose: `vgcparse` turns logs into tables and never interprets them;
`vgcdata` adds interpretation (roles, cleaning rules, model inputs) that can change without re-parsing.
Rendered notebooks (`*.html`, `outputs/`) are git-ignored; commit only final figures for the paper.

## Quick start

```bash
pip install -e ".[stream,dev]"          # pyarrow, pandas, ijson (streaming for the 1.6 GB files), pytest
pytest                                  # 12 tests on real battles in tests/fixtures

python -m vgcparse import-downloads     # move already-downloaded logs from ~/Downloads into data/raw, or
python -m vgcparse download             # fetch them from Hugging Face (pip install huggingface_hub)

python -m vgcparse count   "data/raw/*.json"                       # battles per file (streams)
python -m vgcparse show    data/raw/logs_gen9vgc2023regd.json --table pokemon
python -m vgcparse extract "data/raw/*.json" --out data/processed --workers 4   # ~5 ms/battle/core
python -m vgcparse summary data/processed

python -m vgcdata bt --unit species --team sheet --out data/bt/species_sheet     # BT inputs per regulation
python -m vgcdata roles --formats gen9vgc2024regg                                 # role labels sanity table
```

Then in Python or R:

```python
from vgcparse import load_table, list_formats
battles = load_table("battles")                                   # one row per battle, all formats
mons    = load_table("pokemon", formats=["gen9vgc2025regibo3"])   # one row per (battle, side, team slot)
moves   = load_table("moves", columns=["battle_id", "turn", "species", "move", "damage_dealt", "ko"])
```

```r
# R: install.packages("nanoparquet")  (tiny, no system deps)  or install.packages("arrow")
battles <- nanoparquet::read_parquet("data/processed/gen9vgc2025regi/battles.parquet")
```

`analysis/eda.qmd` is the preliminary EDA and `analysis/bt.qmd` the Bradley–Terry fit (tidyverse; render with Quarto or `rmarkdown::render`). Notes for the BT side: `docs/bradley-terry-notes.md`.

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
