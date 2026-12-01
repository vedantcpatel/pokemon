# bt/: the paired-comparison (Bradley–Terry) side

Vedant Patel's part of the repository: the team model, the JQAS paper built on it and its Shiny app. The repository
root holds four folders: `bt/` (this one), `nn/` (Jacob You's neural side), `shared/` (the log parser, the table
builders and the documentation both sides use) and `data/` (the battle tables `bt/` reads). Every script finds the
root by `pokemon.Rproj`, so that file stays at the root.

Outside this folder, the scripts read only `pokemon.Rproj` and `data/processed/`: `model.qmd` reads the `battles`
and `pokemon` tables of every format folder there, and the paper scripts also read `players`. The app runs from
`app/data/` alone once it is built, and the paper renders from `paper/` alone.

| folder | what it holds | in git |
|---|---|---|
| `model/` | `model.qmd` (data, design, ridge tuning, Firth fit), `roster.qmd` (pick values, posterior draws, worked examples) and `vis.qmd` (figures from the saved fit) | yes |
| `paper/` | the manuscript package: `manuscript.qmd`, `supplement.qmd`, `title-page.qmd`, their R helpers, the small tables they read (`data/`, no identifiers) and the scripts that make those tables (`scripts/`, `simulation/`, `checks/`). See `paper/README.md`. | yes |
| `app/` | the Shiny app, the scripts that build its data, and its checks. See `app/README.md`. | yes (`app/data/`: your call) |
| `output/` | everything the notebooks and scripts write: fits, posterior draws, the paper's raw outputs. `output/paper/test_predictions.csv` holds battle ids. | no, ignored |

## Setup

1. Steps 1 to 4 of the main [README](../README.md): clone, `pip install -e ".[stream]"`, download the logs and
   parse them into `data/processed/`. The parser is in `shared/src/`; nothing else from `shared/` or `nn/` is needed.
2. R (4.2 or later) with Quarto, and TeX for the PDFs (`tinytex::install_tinytex()`).
3. The R packages the notebooks and scripts load:
   `install.packages(c("tidyverse", "Matrix", "arrow", "knitr", "scales", "ggrepel", "jsonlite", "stringi", "zip", "MASS"))`
   (`nanoparquet` can stand in for `arrow`), and for the app `install.packages(c("shiny", "bslib", "DT", "plotly"))`.

## Run order

From the repository root, with R, Quarto and (for the PDFs) TeX. Steps 3 to 5 are for the paper, 6 for the app.

1. `quarto render bt/model/model.qmd` reads `data/processed/` and writes `bt/output/bt_model/`.
   `data/processed/` is built by the parser in `shared/src/` (see the main README).
2. `quarto render bt/model/roster.qmd` writes `bt/output/roster/`.
3. `Rscript bt/paper/scripts/paper_outputs.R --test` writes `bt/output/paper/`. The test games are scored once, so
   use `--test` only for the final run. Copy the tables the manuscript reads (the files already in
   `bt/paper/data/paper/`) from there into `bt/paper/data/paper/`. Never copy `test_predictions.csv` (battle ids)
   or a `log.txt` (it records a local path).
4. `Rscript bt/paper/scripts/review_checks.R` and `Rscript bt/paper/scripts/followup_checks.R` write
   `bt/output/paper/review/` and `bt/output/paper/followup/`. Copy those two folders into `bt/paper/data/paper/`,
   again without `log.txt`.
5. Inside `bt/paper/`: `Rscript scripts/regulation_f_eligibility.R`, then `quarto render manuscript.qmd`,
   `quarto render supplement.qmd` and `quarto render title-page.qmd` (PDF only).
6. `Rscript bt/app/refit_all_games.R` (after step 3) writes `bt/output/bt_model_all/`; `Rscript bt/app/build_data.R`
   writes `bt/app/data/`; `shiny::runApp("bt/app")` starts the app.

## Conventions

- One copy of each file. The paper's scripts live only in `paper/scripts/`.
- Nothing in `output/` is edited by hand or committed. Outside it, only `paper/data/` and `app/data/` hold results.
- Versions are kept by git, not by folder names: tag a submission (for example `git tag jqas-submission-1`)
  instead of copying the paper folder.
- A superseded file that git tracks is deleted with `git rm` (git keeps every version). One that git never
  tracked, and that you want to keep, goes to a `deprecated/` folder outside the repository.
- In a scratch copy of the old layout without a `bt/` folder (the simulations and the app checks build those),
  the scripts fall back to the old places (`analysis/`, `output/`, `app_bt/`), so those checks still run as written.
