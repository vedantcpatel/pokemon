# The app (paired-comparison model)

A Shiny app that puts the Bradley–Terry team model of `bt/model/model.qmd` in front of players.

| page | what it answers | where the numbers come from |
|---|---|---|
| **Matchup** | How likely is my team to beat this one, and why? | the ridge fit on the two pasted sheets: strengths, teammate terms, matchup terms |
| **Build** | Who should join a half-built team? Who counters this opponent? | every candidate put on the team, open slots filled from the field, finished six-against-six games averaged |
| **My team** | Which common teams are bad for me? What single change helps? | the fit against the most played teams of the games the model was fitted on |
| **Pokémon** | Rating, value as a pick, best and worst teammates and opponents | the fitted terms with their intervals, next to the raw counts |
| **Teams** | The most played teams, their record and how they fare against the field | games + the fit |
| **Meta** | Strength against usage, pair terms among the most used, who is used with whom | the fitted terms + co-occurrence |
| **About** | What the model is, how well it predicts, whether each part earns its place | the paper's held-out test games (all-games refit), or the validation games (training fit) |

## Running it

```r
install.packages(c("shiny", "bslib", "DT", "plotly", "ggrepel", "tidyverse", "Matrix", "jsonlite"))   # once
```

```bash
# from the repository root, after rendering bt/model/model.qmd (5 x 7 x 7 penalty grid) and bt/model/roster.qmd
Rscript bt/paper/scripts/paper_outputs.R --test   # once, for the paper: scores the held-out test games
Rscript bt/app/refit_all_games.R      # refits on every game with the paper's penalties -> bt/output/bt_model_all/
Rscript bt/app/build_data.R           # builds bt/app/data/<regulation>/ from that refit
```

The public app uses the refit on all games (decided 2026-11-26), so its advice reflects the newest games. Its numbers
therefore differ slightly from the paper's, which come from the fit on training + validation games. To build the app
from model.qmd's training fit instead, set `fit_source <- "training"` in `build_data.R` and skip the first two lines.

```r
shiny::runApp("bt/app")            # from the repository root
```

In RStudio: open `bt/app/build_data.R` and press **Source**, then open `bt/app/app.R` and press **Run App**.

There is no separate engine to start: the model is a set of coefficients, so the engine is `R/engine.R` and
runs inside the app.

## Files

```
bt/app/
  app.R             the pages
  refit_all_games.R bt/output/bt_model/*.rds  ->  bt/output/bt_model_all/*.rds (the paper's model refitted on every game)
  build_data.R      bt/output/bt_model_all/*.rds (or bt/output/bt_model/)  ->  data/<regulation>/
  R/helpers.R       data loading, labels, formatting
  R/engine.R        the prediction engine: matchup, picks, build, threats, improve
  R/plots.R         figures
  data/<regulation>/  engine.rds (coefficients, posterior draws, counts, the field) and the small tables
  checks/           scripts that test the engine and the app on simulated games, and the app on the Regulation F data
  CHANGES.md        changes to the pages, each with its reason
```

## Rebuilding its inputs

`refit_all_games.R` reads `bt/output/bt_model/` (model.qmd's checkpoints), checks that the tuning used the paper's 5 x 7 x 7
grid and that `bt/output/paper/test_metrics.csv` exists (the test games must be scored before they are fitted), rebuilds
the species list, the pair terms and the usage weights from all games with the paper's thresholds, refits the ridge
model with the penalties the validation games selected, and saves `bt/output/bt_model_all/` in the same layout, with a
`summary.txt` comparing the refit with the paper's fit.

`build_data.R` reads `prepared.rds`, `ridge_tuning.rds` and `model_data.rds` from `bt/output/bt_model_all/`
(`fit_source = "all_games"`) or `bt/output/bt_model/` (`"training"`). It needs the ridge stage only, not the Firth fit.
It reuses the posterior draws of `bt/model/roster.qmd` when they match the fit and otherwise computes them (one
Cholesky factorisation of the penalised information matrix; seconds at a few thousand terms, longer at tens of
thousands). For the all-games refit it always computes them, from all games. The About page's checks come from the
validation games for the training fit; for the refit, which has seen every game, they are the paper's checks on the
held-out test games, read from `bt/output/paper/` (`block_slopes.csv`, `block_log_loss.csv`, `test_metrics.csv`,
`test_predictions.csv`, `test_calibration_bins.csv`).

Settings at the top of the script:

| setting | default | meaning |
|---|---|---|
| `min_together` | 1 | a suggested Pokémon must have shared a training team sheet with every teammate at least this often |
| `restricted`, `max_restricted` | none | species the regulation limits per team, and how many a team may carry. **Empty by default: fill it in for a regulation with restricted Pokémon**, or suggestions may break the rule wherever nobody happened to break it in the data |
| `fill` | `"usage"` | open slots are filled by usage or uniformly |
| `level` | 0.90 | interval level |
| `n_draws` | 1000 | posterior draws kept, as in the paper; they set the size of `engine.rds` (about 2 bytes per term per draw) |
| `fit_source` | `"all_games"` | `"all_games"` reads the refit of `refit_all_games.R`; `"training"` reads model.qmd's training fit |
| `n_field`, `n_teams` | 200, 300 | teams in "the field", teams listed on the Teams page |

## What to keep in mind when reading it

* The model sees six species per side and nothing else. A team with the right species and the wrong sets
  scores the same.
* A pick cannot be scored on a half-finished team: six-against-six results do not identify that (see
  `bt/model/roster.qmd`). Every number on the Build page is an average over finished
  teams, so it depends on how the open slots are filled (by usage, from Pokémon that have shared a team
  sheet with the ones already chosen).
* "Win probability points" are log-odds converted near an even game (0.1 log-odds is about 2.5 points).
* Intervals come from a Laplace approximation around the ridge fit, the penalty acting as the prior. They
  describe uncertainty in the terms, not the luck of a game, and not what the model leaves out. On top of
  them the Build page has simulation noise from the 1,000 random completions (up to 0.02 log-odds between
  two runs with different completions in the checks).
* The best of many noisy candidates is overrated on average. The top suggestion's score ran up to 0.17
  log-odds above its true value in the simulations below. Read `Top 5` and `P(better)`, not only the order.
* Ratings and pair terms are associations in ladder play, not experiments.
* Names are matched after dropping case, spaces and punctuation. A pasted name that is not in the model is
  scored as the pooled rare Pokémon and reported under the result, with similar names from the model, so a
  forme spelled differently from the data is visible rather than silent.
* Whether the teammate and matchup terms can be taken at face value on your data is on the About page
  ("Does each part of the model earn its place?"). If a slope is near zero, distrust that column everywhere.
* A Pokémon facing itself (a mirror) has no matchup term: the matchup terms are skew-symmetric, so a mirror
  favours neither side. The Matchup page marks such a cell with `=` rather than the dot used for pairings
  seen too rarely.
* The rows of the About page's log-loss table are separate combinations of the full model's parts (strength
  part; strength + teammate parts; strength + matchup parts; all three), not a running total, and the parts
  are not refitted.

## Checks

All on simulated games with planted effects (no real games were available where this was written):

| check | result |
|---|---|
| engine features against `model.qmd`'s own design matrix, 500 validation games | identical to 1e-15 |
| P(a beats b) + P(b beats a); parts and single terms adding up to the total | exact to 1e-15 |
| pick scores against `roster.qmd`'s `suggest_picks` on the same fit | correlation 0.999 or higher, same top five in all four cases |
| suggested picks, completed rosters, built teams and swaps against the rules | 0 violations in about 138,000 |
| every page driven in a headless browser on two fits (with and without pooled rare species) | no failed outputs |
| every page driven in a headless browser on the Regulation F data of 13 November 2026, at 1280, 1500 and 1600 px wide (2026-11-27) | no failed outputs; the one browser error came from that machine's system copy of plotly |

Pick scores against the planted truth (`checks/truth_check.R`), 40 partial teams per row:

| simulated world | known teammates | rank correlation with truth: engine / strength only | 90% interval coverage | regret of the top pick: engine / strongest candidate (log-odds) |
|---|---|---|---|---|
| ladder-like, repeated teams | 0 / 1 / 3 / 5 | 0.97 / 0.93 / 0.87 / 0.81 vs 0.94 / 0.91 / 0.87 / 0.79 | 87% / 91% / 93% / 92% | 0.00 / 0.04 / 0.01 / 0.09 vs 0.00 / 0.04 / 0.05 / 0.11 |
| strong pair effects | 0 / 1 / 3 / 5 | 0.97 / 0.94 / 0.90 / 0.88 vs 0.95 / 0.92 / 0.88 / 0.87 | 83% / 89% / 93% / 94% | 0.11 / 0.08 / 0.08 / 0.10 vs 0.11 / 0.17 / 0.25 / 0.34 |

So the pair terms help most where pair effects are strong, and little where they are sparse; coverage is a
little under 90% for the first pick, where intervals are narrowest. (The row with no known teammates is a
single case per world.) None of this says how the app does on real games: that is what the About page is for.
