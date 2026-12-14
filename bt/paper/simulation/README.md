# Simulation scripts behind Section 6

These scripts produce `data/simulation/`, the simulation study of Section 6 (Section 5 and Supplementary Section S3
of the short version). `run_all.sh` runs the whole study in a scratch folder and collects the results; every step is
seeded, so a rerun gives the same files. The current files were made on 2026-12-13 with R 4.3.3, by the steps of
`run_all.sh` (several run side by side), after the change to closed-form intervals (see `../README.md`, "Intervals").
Against the first run of 2026-11-25 and 2026-11-26:

* every fit, penalty, log-loss, slope, rank correlation, regret, optimism and team rating came out the same (the
  scenario files byte for byte, the replicate fits up to floating-point rounding, at most 4e-8);
* the interval coverage changed by the Monte Carlo error of reading interval ends from 1,000 draws: over all
  candidates by at most 0.009 in any fit, and for the top pick in 23 of the 1,440 replicate situations (at most 4 of a fit's 60). The abstract's
  summary is now 93% to 96% and 72% (it was 93% to 95% and 74%);
* the seed test's interval half-widths changed by at most 0.001, and its timings rose from 0.9 to 1.6 seconds a
  recommendation to 1.8 to 2.5 seconds, because the closed form multiplies by the dense posterior covariance; on the
  same machine, unloaded, the earlier draw-based `roster.qmd` took 1.0 to 1.8 seconds;
* the pooled-species world (`run_other.sh`) is now fitted with the paper's grid, like every other fit (it had used the
  4 × 4 pair grid with the strength penalty fixed at 1e-4); its rule counts (`other/rules.csv`) are unchanged, and
  the example tables in `other/rules_output.txt` changed with the fit;
* the runs with the 4 × 4 pair grid and the strength penalty fixed (`strong`, `weak`, `null`), which no version of the
  paper used, were dropped.

```
SIM_DIR=<scratch folder> MODEL_DIR=<folder with model.qmd and roster.qmd> P=2 bash run_all.sh
```

`MODEL_DIR` defaults to `bt/model`. The runs of 2026-12-13 used `model.qmd` and `roster.qmd` as they are there,
including the bt_dir line, which in a scratch folder without a `bt/` folder points at the scratch folder itself. Each
scenario folder is a copy of the repository in its layout before the move to `bt/` (`pokemon.Rproj`, `analysis/`,
`output/`), in which `model.qmd` and `roster.qmd` still work. `P` is the number of replicates fitted at once; the
evaluation of a 150,000-game replicate takes about 6 GB of memory.

| script | what it does |
|---|---|
| `run_all.sh` | the whole study, in order: the worlds, the refits with other grids, the tests, the replicates (`replicates/`), the pooled-species check and `collect.R`. `DRY=1` prints the steps only |
| `simulate_games.R` | draws a world (70 species, planted strengths, teammate and matchup terms) and its games, saved as model.qmd's `model_data` checkpoint |
| `run_scenario.sh` | builds one scenario: draws its games, fits model.qmd's ridge stage with model.qmd's 5 × 7 × 7 grid and puts roster.qmd beside the fit; arguments are folder, games, seed, strength SD, pair SD and usage threshold |
| `make_variant.sh` | copies a scenario's games and fit script with another penalty grid (`plain`, `fine` or `coarse_tuned`; see below) |
| `test_scenario.sh` | optionally fits a scenario (`fit`), then runs `truth_test_csv.R` and `team_rating_test.R` on it, and `seed_test.R` with `seed` |
| `truth_test_csv.R` | the 60 situations of Section 6: tool against the planted truth; writes `truth_results.csv` |
| `team_rating_test.R` | built and random teams, predicted against true win probability |
| `seed_test.R` | the same situations with two random seeds |
| `run_other.sh`, `rules_test.R` | the pooled-species and restricted-species check (`sim_other`) |
| `collect.R` | gathers the outputs into `data/simulation/<scenario>/` and `data/simulation/other/` for the manuscript |
| `replicates/` | the replicated study: five new sets of games per world plus the original set, each fitted and evaluated from scratch (see `replicates/README.md`) |
| `firth_check.R` | Firth fit of all three blocks against the ridge fit and the Firth strengths-only fit, on the validation games; run from `sim_strong_fine/analysis` and `sim_weak_fine/analysis` (its ridge row matches those fits), its `firth_check.csv` copied to `data/simulation/firth/strong.csv` and `weak.csv`. The paper reads only the two Firth rows, which depend on the games alone (the same games as every fit of the scenario), not on any penalty or interval, so it was not rerun |
| `partial_roster_identification.R` | the 12-species identification check behind the identification figure (`fig-identification`); `identification_check()` in `R/figures.R` reproduces it with the same seed |

Scenarios: strong (60,000 games, world seed 1, strength SD 0.25, pair SD 0.35), weak (150,000, seed 2, 0.12, 0.12), null
(150,000, seed 3, 0.12, 0), all with a usage threshold of 100 sheets. Each was fitted on the same games with the paper's
5 × 7 × 7 grid, the strength penalty chosen on the validation games too (`strong_tuned`, `weak_tuned`, `null_tuned`), and
with the 7 × 7 pair grid and the strength penalty fixed at 1e-4 (`strong_fine`, `weak_fine`, `null_fine`); the strong games
also with the 4 × 4 pair grid and the five strength penalties (`strong_coarse_tuned`). Section 6 reports the three `_tuned`
scenarios, keeps `strong_coarse_tuned` as the coarse-grid comparison, and quotes the `_fine` runs where it compares a fixed
strength penalty. Selected penalties (strength / teammate / matchup): strong 3e-4 / 0.003 / 0.003, weak 1e-3 / 0.01 / 0.01,
null 1e-3 / 0.1 / 0.1; with the 4 × 4 pair grid, strong 3e-4 / 0.01 / 0.01. `sim_other` repeats the strong settings with
world seed 4, a usage threshold of 1,500 sheets and restricted species Mon03, Mon09, Mon15 and Mon22, at most one per team.
