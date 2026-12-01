# Replicated simulation (Section 6)

Each world of Section 6 (strong, weak and no pair effects) is held fixed, and the whole procedure is rerun on new sets
of games: screening, penalty selection on the validation games, the fit, and the evaluation against the planted truth.
Run 2026-11-26 with R 4.3.3. The scripts expect to sit in a folder `rep/` next to the scenario folders of
`../README.md` (`sim_strong_tuned`, `sim_weak_tuned`, `sim_null_tuned`, `sim_strong_coarse_tuned`), whose
`analysis/` scripts and `truth.rds` they reuse.

| file | what it does |
|---|---|
| `simulate_games_rep.R` | `simulate_games.R` with a sixth argument: the world is drawn with the world seed as before, then the games are drawn with the games seed |
| `run_one.sh <scenario> <r>` | one replicate: games seed 1000 × world seed + r (world seeds 1 strong, 2 weak, 3 null), fit with the 5 × 7 × 7 grid, evaluation; for the strong world the same games are also fitted with the coarser pair grid (`strongcoarse`). Replicates 1 to 5 are run; larger r are skipped |
| `run_batch.sh`, `jobs.txt` | runs `run_one.sh` for the jobs listed, four at a time |
| `run_r0.sh` | evaluates the original fits of Section 6 as replicate 0, on copies |
| `rep_eval.R` | the evaluation: the 60 situations of `truth_test_csv.R` (same design and seed) plus the top pick's coverage and optimism, planted pairs with a term, how well the fitted design reproduces the true log-odds, and the beam-search teams |
| `rerun_evals.sh <tags>` | reruns `rep_eval.R` for replicates whose evaluation stopped (the first version of the representability check ran out of memory on the 150,000-game worlds; the fits were kept and only the evaluation was rerun) |
| `collect_replicates.R <rep folder> <data/simulation>` | writes `data/simulation/replicates/fits.csv` (one row per fit) and `situations.csv` (one row per situation) |

`R/simulation.R` (`replicate_summary()`) reads those two files for Table 3, Figure 3 and the text of Section 6, and
`check_replicates()` stops the render if a qualitative claim in that text no longer holds.
