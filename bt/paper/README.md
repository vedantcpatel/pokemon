# Manuscript for JQAS

This folder is `bt/paper/` in the repository.

`manuscript.qmd` is the paper and the only file to edit for the main text. Earlier drafts were assembled
from `parts/*.qmd`; that workflow is retired, so edits go straight into `manuscript.qmd`.

| File | What it is |
|---|---|
| `manuscript.qmd` | The paper (abstract to references). Renders to `manuscript.pdf` |
| `supplement.qmd` | Supplementary material: proofs (the rank of the complete design, Proposition S1, and Proposition 5.3), the numerical checks, further simulation checks, the rule clauses kept by the filtering and the follow-up analyses of the real games (S5). |
| `title-page.qmd` | The separate title page that double-anonymized review needs. |
| `references.bib`, `jqas-harvard.csl` | References and the JQAS citation style. `% CHECK:` comments in the .bib mark fields not yet verified. |
| `gaps.lua` | Prints placeholders in red, so that open items are easy to find. |
| `R/` | Helpers sourced by the setup chunk: figures, simulation summaries (`simulation.R`, including the replicate summary of Section 6), Section 7 (`application.R`) the sentences that report `scripts/review_checks.R`, `scripts/followup_checks.R` and `scripts/regulation_f_eligibility.R` (`review.R`), and those that report `scripts/third_review_checks.R` and the per-game test file (`third.R`). |
| `data/paper/` | Outputs of `scripts/paper_outputs.R` on the real data (training fit and the `--test` run). |
| `data/paper/review/` | Outputs of `scripts/review_checks.R` on the real data. Until it exists, the sentences and tables that use it render as red `[REVIEW: …]` placeholders. `bt/output/paper_review.zip` holds a `review/` folder: unzip it inside `data/paper/`. |
| `data/paper/followup/` | Outputs of `scripts/followup_checks.R` on the real data: the corrected sheet checks and exclusion refits, the test games after 31 March 2026, the comparison with the rating difference, and `test_games.csv` (one row per test game, without identifiers). Until it exists, the sentences and tables that use it render as `[REVIEW: …]` placeholders. `bt/output/paper_followup.zip` holds a `followup/` folder: unzip it inside `data/paper/`. |
| `data/paper/third/` | Outputs of `scripts/third_review_checks.R` on the real data: exact Laplace standard deviations, the decisions between the leading candidates, usage-weighted against uniform completions, completions with a pooled member, standard errors that allow for shared players and, with `--refits B`, refits on resampled training games. The files here come from the run of 27 November 2026 with `--refits 100` (its `log.txt` is left out). Without this folder, the sentences and tables that use it render as red `[THIRD: …]` placeholders; to refresh it, unzip a new `bt/output/paper_third.zip`, which holds a `third/` folder, inside `data/paper/`. |
| `data/paper/regulation_f_eligibility.csv` | One row per name in the species column, with what the official Regulation F rules say of it; written by `scripts/regulation_f_eligibility.R` from `data/paper/species_usage.csv`, `data/paper/review/pooled_names.csv` and the tables in `scripts/reference/`. |
| `data/simulation/`, `data/checks/` | Outputs of the simulation study and of the numerical checks. `data/simulation/replicates/` holds one row per fit (`fits.csv`) and per situation (`situations.csv`) for the replicated simulation of Section 6. |
| `figures/` | `app_build.png` (the figure of the Build page), cropped to the results panel from `app_build_full.png`, the full screenshot, so that its text prints at about 6 to 6.5 pt in a 6.5 in wide figure. |
| `scripts/`, `simulation/`, `checks/` | The scripts that produce `data/`. `scripts/review_checks.R`, `scripts/followup_checks.R` and `scripts/third_review_checks.R` run on the real games after `paper_outputs.R --test` (see their headers); `scripts/regulation_f_eligibility.R` (packages `tidyverse` and `stringi`) runs here, from this folder, on the reference tables in `scripts/reference/` (regional Pokédex numbers from PokeAPI and the official list of other eligible Pokémon); `simulation/replicates/` holds the replicate runner (`run_one.sh`, `rep_eval.R`, `simulate_games_rep.R`, `run_r0.sh`) and `collect_replicates.R`, which writes `data/simulation/replicates/`. |

## Rendering

From this folder, with R (packages `ggplot2` and `knitr`), Quarto and a TeX installation. Each file renders to PDF only:

```
quarto render manuscript.qmd
quarto render supplement.qmd
quarto render title-page.qmd
```
