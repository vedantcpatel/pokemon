# Simulation scripts behind Section 6

These are the scripts that produced `data/simulation/`, run on 2026-11-25 and 2026-11-26 with R 4.3.3 in a scratch folder.
The shell scripts take that scratch folder from the environment variable `SIM_DIR` (default `sim`), and `run_other.sh` takes the folder with `run_scenario.sh` from `CHECKS_DIR` (default `code/roster/checks`).

Each scenario folder is a copy of the repository in its layout before the move to `bt/` (`pokemon.Rproj`,
`analysis/`, `output/`; `model.qmd` and `roster.qmd`, now in `bt/model/`, still work there), built by
`code/roster/checks/run_scenario.sh` from the project, which calls `simulate_games.R` and then the model code.

| script | what it does |
|---|---|
| `simulate_games.R` | draws a world (70 species, planted strengths, teammate and matchup terms) and its games, saved as model.qmd's `model_data` checkpoint |
| `run_scenario.sh` (in `code/roster/checks/`) | builds one scenario: arguments are folder, games, seed, strength SD, pair SD and usage threshold |
| `truth_test_csv.R` | the 60 situations of Section 6: tool against the planted truth; writes `truth_results.csv` |
| `team_rating_test.R` | built and random teams, predicted against true win probability |
| `seed_test.R` | the same situations with two random seeds |
| `rules_test.R` | the pooled-species and restricted-species check (`sim_other`) |
| `run_tests.sh`, `run_more.sh`, `run_other.sh` | the order in which the above were run; `run_more.sh` also fits the finer penalty grid (`sim_strong_fine`) |
| `run_fine.sh` | refits the weak and null scenarios with the 7 × 7 penalty grid of Section 4.4 (`sim_weak_fine`, `sim_null_fine`; added 2026-11-26 for DEC-5) and reruns the tests on them |
| `run_tuned.sh` | refits the strong, weak and null scenarios with the strength penalty chosen on the validation games too, over the 5 × 7 × 7 grid of Section 4.4 (`sim_strong_tuned`, `sim_weak_tuned`, `sim_null_tuned`; added 2026-11-26), and reruns the tests on them |
| `run_coarse_tuned.sh` | the strong scenario's games with the 4 × 4 pair grid and the same five strength penalties (`sim_strong_coarse_tuned`), with the tests |
| `run_coarse_wn.sh` | the weak and null games with the 4 × 4 pair grid and the five strength penalties, fits only, to compare the selected penalties (`sim_weak_coarse_tuned`, `sim_null_coarse_tuned`) |
| `firth_check.R` | DEC-3 evidence: Firth fit of all three blocks against the ridge fit and the Firth strengths-only fit, on the validation games; writes `firth_check.csv` in the scenario's `analysis/` folder |
| `collect.R` | gathers the outputs into `data/simulation/<scenario>/` for the manuscript |
| `truth_test.R`, `partial_roster_identification.R` | earlier versions kept for reference |
| `replicates/` | the replicated simulation of Section 6: five new sets of games per world plus the original set, each fitted and evaluated from scratch (see `replicates/README.md`; added 2026-11-26 as a follow-up analysis) |

Scenarios: strong (60,000 games, strength SD 0.25, pair SD 0.35), weak (150,000, 0.12, 0.12), null
(150,000, 0.12, 0). Each was fitted three ways on the same games: with the earlier 4 × 4 pair grid and the strength penalty
fixed at 1e-4 (`strong`, `weak`, `null`), with the 7 × 7 pair grid and the strength penalty fixed (`strong_fine`, `weak_fine`,
`null_fine`), and with the paper's 5 × 7 × 7 grid, the strength penalty chosen too (`strong_tuned`, `weak_tuned`, `null_tuned`).
Section 6 reports the three `_tuned` scenarios, keeps `strong_coarse_tuned` (4 × 4 pair grid, five strength penalties) as the
coarse-grid comparison, and quotes the `_fine` runs where it compares a fixed strength penalty. Selected penalties (strength /
teammate / matchup): strong 3e-4 / 0.003 / 0.003, weak 1e-3 / 0.01 / 0.01, null 1e-3 / 0.1 / 0.1; with the 4 × 4 pair grid,
strong 3e-4 / 0.01 / 0.01 and the same as the fine grid for weak and null. Also `sim_other` (strong, usage threshold 1,500, restricted
species Mon03, Mon09, Mon15 and Mon22 with at most one per team).
