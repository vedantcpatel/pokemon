# Manuscript for JQAS

This folder is `bt/paper/` in the repository.

The paper comes in three lengths, each in its own folder with its own manuscript, supplement and title page:

| Folder | Main text | Supplement | What it is |
|---|---|---|---|
| `full/` | 74 pages, about 17,400 words; 5 tables, 8 figures | 21 pages | The complete paper, as it stood after the fourth round of revisions; since then the layout of its tables (see Tables, below), one word in the Discussion ("usually both sheets", as in Section 7.2), and its intervals, now in closed form (see Intervals, below), have changed. |
| `medium/` | 50 pages, about 9,600 words; 5 tables, 5 figures | 27 pages | The same sections and labels as `full/`, each shortened; the follow-up checks on the real games are summarized in a sentence each, with their tables in Supplementary Section S5, and three figures move to a new Section S6. |
| `short/` | 30 pages, about 5,400 words; 3 tables, 2 figures | 36 pages | Eight sections (related work joins the introduction); the simulation design and full results move to Supplementary Section S3, further figures and tables of the real games to S6, and the meaning of the constraints, the swap proposition and other details of the method to S7. |

Pages count the main text from the first page through the references, double-spaced with line numbers. Sections S1 to
S5 of the supplement cover the same subjects under the same numbers in all three versions. In `medium/` and `short/`,
S3 and S5 also hold the detail that their main text no longer gives (S5 keeps the same 15 tables); in `short/`, S3
("Simulation design and further results") also holds the simulation design and the full table of results. The PDFs
in each folder were rendered from the files beside them.

| File | What it is |
|---|---|
| `<version>/manuscript.qmd` | The paper (abstract to references). Renders to `<version>/manuscript.pdf`. |
| `<version>/supplement.qmd` | Supplementary material: proofs (the rank of the complete design, Proposition S1, and the uniform-completion proposition), the numerical checks, the simulation results, the rule clauses kept by the filtering and the follow-up analyses of the real games (S5), and in `medium/` and `short/` the material that their main text moved out (S6, and S7 in `short/`). References to the main text ("Proposition 5.3", "Section 7.2") are typed by hand and follow the numbering of the manuscript in the same folder; the map `mt` in the setup chunk renumbers those in the sentences written by `R/review.R` and `R/third.R`. |
| `<version>/title-page.qmd` | The separate title page that double-anonymized review needs. It counts the words, tables and figures of the manuscript in the same folder each time it is rendered. |
| `references.bib`, `jqas-harvard.csl` | References and the JQAS citation style. |
| `gaps.lua` | Prints placeholders in red, so that open items are easy to find. |
| `R/` | Helpers sourced by the setup chunks of all three versions: figures, simulation summaries (`simulation.R`, including the replicate summary of the simulation study), the application (`application.R`), the sentences that report `scripts/review_checks.R`, `scripts/followup_checks.R` and `scripts/regulation_f_eligibility.R` (`review.R`), and those that report `scripts/third_review_checks.R` and the per-game test file (`third.R`). `versions.R` holds the shorter sentences that `medium/` and `short/` use in place of the longer ones in `review.R` and `third.R`, from the same files. `figures.R` also holds `kable_fit()`, which every table goes through (see Tables, below). |
| `data/paper/` | Outputs of `scripts/paper_outputs.R` on the real data (training fit and the `--test` run). |
| `data/paper/review/` | Outputs of `scripts/review_checks.R` on the real data. Until it exists, the sentences and tables that use it render as red `[REVIEW: …]` placeholders. `bt/output/paper_review.zip` holds a `review/` folder: unzip it inside `data/paper/`. |
| `data/paper/followup/` | Outputs of `scripts/followup_checks.R` on the real data: the corrected sheet checks and exclusion refits, the test games after 31 March 2026, the comparison with the rating difference, and `test_games.csv` (one row per test game, without identifiers). Until it exists, the sentences and tables that use it render as `[REVIEW: …]` placeholders. `bt/output/paper_followup.zip` holds a `followup/` folder: unzip it inside `data/paper/`. |
| `data/paper/third/` | Outputs of `scripts/third_review_checks.R` on the real data: exact Laplace standard deviations, the decisions between the leading candidates, usage-weighted against uniform completions, completions with a pooled member, standard errors that allow for shared players and, with `--refits B`, refits on resampled training games. `example_decisions.csv`, `example_swap.csv` and `completion_policy.csv` come from the run of 13 December 2026 (sections 1 to 3, closed-form intervals); the other files from the run of 27 November 2026 with `--refits 100`, which the change of 13 December does not touch (the `log.txt` files are left out). Without this folder, the sentences and tables that use it render as red `[THIRD: …]` placeholders; to refresh it, unzip a new `bt/output/paper_third.zip`, which holds a `third/` folder, inside `data/paper/`. |
| `data/paper/regulation_f_eligibility.csv` | One row per name in the species column, with what the official Regulation F rules say of it; written by `scripts/regulation_f_eligibility.R` from `data/paper/species_usage.csv`, `data/paper/review/pooled_names.csv` and the tables in `scripts/reference/`. |
| `data/simulation/`, `data/checks/` | Outputs of the simulation study and of the numerical checks. `data/simulation/replicates/` holds one row per fit (`fits.csv`) and per situation (`situations.csv`) for the replicated simulation study. |
| `figures/` | `app_build.png` (the figure of the Build page), cropped to the results panel from `app_build_full.png`, the full screenshot, so that its text prints at about 6 to 6.5 pt in a 6.5 in wide figure. |
| `scripts/`, `simulation/`, `checks/` | The scripts that produce `data/`. `scripts/review_checks.R`, `scripts/followup_checks.R` and `scripts/third_review_checks.R` run on the real games after `paper_outputs.R --test` (see their headers); `scripts/regulation_f_eligibility.R` (packages `tidyverse` and `stringi`) runs here, from this folder, on the reference tables in `scripts/reference/` (regional Pokédex numbers from PokeAPI and the official list of other eligible Pokémon); `simulation/run_all.sh` reruns the whole simulation study and writes `data/simulation/` (see `simulation/README.md`); `simulation/replicates/` holds the replicate runner (`run_one.sh`, `rep_eval.R`, `simulate_games_rep.R`, `run_r0.sh`) and `collect_replicates.R`, which writes `data/simulation/replicates/`. |

## Intervals: closed form, with draws for ranks (2026-12-13)

Every interval in the paper is for a quantity linear in the coefficients (a single term, a pick value, a gap between two
candidates, the gain from a change), which is exactly normal under the Laplace approximation. Since 2026-12-13 these
intervals are computed in closed form, estimate ± 1.645 (l'Q⁻¹l)^½, and the probability that such a quantity is positive
as Φ(estimate / sd). The 1,000 posterior draws are kept for what is not linear: the probability of ranking first or among
the five best, and win probabilities averaged over completions.

* `bt/model/roster.qmd` saves `bt/output/roster/posterior_cov.rds` (Q⁻¹, about 0.4 GB for the training fit) beside the
  unchanged `posterior_draws.rds`, and `suggest_picks()`, `suggest_swaps()`, `explain_pick()` and the partner and counter
  tables use it (`lin_sd()`, `term_sd()`, `prob_pos()`).
* `scripts/third_review_checks.R` writes the closed form under the plain column names and, as a check, the same
  intervals and probabilities read from the draws in `*_draws` columns; it takes Q⁻¹ from `roster.qmd`.
* `data/paper/` was refreshed on 2026-12-13 from the rerun of `roster.qmd`, `paper_outputs.R --test` and
  `third_review_checks.R` (sections 1–3): the six `roster_*.csv` tables of picks, swaps and pair terms,
  `top_pair_terms.csv`, and `third/example_decisions.csv`, `example_swap.csv` and `completion_policy.csv`. Every other
  file was byte-identical in the rerun and was left as it was. The rerun stopped at section 4 (it could not find
  `data/processed/`), so `third/test_differences_by_player.csv`, `test_players.csv` and the refit files are those of
  27 November; the change does not touch them.
* The simulation study (`data/simulation/`) was rerun on 2026-12-13 with the same `roster.qmd`. The fits of the
  seven scenarios and 24 replicates, and every measure that is not an interval or a timing, came out the same. Interval
  coverage and the seed test's half-widths moved slightly (by at most 0.009 and 0.001), because the interval ends no
  longer carry the Monte Carlo error of 1,000 draws, and the seed test's timings rose to 1.8 to 2.5 seconds a
  recommendation (the dense covariance product). The pooled-species world is now fitted with the paper's grid; its
  rule counts are unchanged. Details are in `simulation/README.md`.
* The app (`bt/app/`) keeps reading its intervals from the draws: it stores 1,000 draws, not the dense covariance of the
  refit's coefficients, so that it can score any team.

## Rendering

From this folder (`bt/paper/`), with R (packages `ggplot2` and `knitr`), Quarto and a TeX installation. Each file
renders to PDF only, beside its source; the code in each file runs from this folder (`root.dir: ".."`), so `R/`, `data/`
and `figures/` are shared. Render each title page after its manuscript, so that its counts and the manuscript PDF
describe the same text:

```
quarto render full/manuscript.qmd
quarto render full/supplement.qmd
quarto render full/title-page.qmd
```

and likewise for `medium/` and `short/`. A change to a shared file in `R/` or `data/` changes all three versions, so
render all nine files after one. Render in a UTF-8 locale (the default on macOS); in a plain C or POSIX locale, R
writes characters such as é, ² and – as `<U+00E9>`, `<U+00B2>` and `<U+2013>` in the supplements and title pages
(`LC_ALL=C.UTF-8 quarto render ...` avoids it on Linux).

## Tables

Every table is a pipe table from `knitr::kable()` passed through `kable_fit()` (`R/figures.R`), which sets the column
widths from an estimate of each column's printed width so that numbers and intervals stay on one line and only longer
text wraps. Table chunks use `results: asis`, so that a table that runs onto a second page repeats its header there but
not its caption. The LaTeX header of each file sets tables single-spaced in small type and starts a table on a new page
when the rest of the current page cannot hold its caption and all its rows, for tables whose rows fill less than three
quarters of a page in the manuscripts and less than a quarter of a page in the supplements; longer tables may break
between rows.
