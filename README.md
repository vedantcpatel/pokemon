# pokemon — statistical ranking of competitive Pokémon (VGC, Scarlet/Violet)

Duke StatSci independent study, 2026. Two linked projects on the same data:

* **Neural-network battle-outcome modelling** (Jacob You), in [`nn/`](nn/README.md)
* **Generalized Bradley–Terry skill scores per Pokémon** (Vedant Patel), in [`bt/`](bt/README.md)

Both read the battle tables in `data/processed/`, which the parser in [`shared/`](shared/README.md) builds
from the public Showdown logs. The BT side uses a small subset (team compositions and the winner), the
NN side uses the full team sheets.

## Layout

```
bt/              the Bradley–Terry side: model notebooks, the JQAS manuscript and its Shiny app   (bt/README.md)
nn/              the neural side: the vgcnn package, its results notebooks, scripts, damage
                 calculator wrappers and Shiny app                                                (nn/README.md)
shared/          what both sides use: the log parser (vgcparse), the table builders and cleaning
                 rules (vgcdata), their tests, the data notebooks and the shared documentation    (shared/README.md)
data/            the battle tables both sides read (data/processed/, git-ignored) and the
                 committed reference tables (data/reference/)
pokemon.Rproj    stays at the root: every notebook and R script finds the repository root by this file
pyproject.toml   one `pip install -e .` installs the three Python packages (vgcparse, vgcdata, vgcnn)
```

`data/` is not inside `shared/` because the scripts on both sides read `data/processed/` from the
repository root. Run every command below from the repository root unless it says otherwise.

## Getting started (both sides)

You need **Python ≥ 3.9**, **R ≥ 4.2** with RStudio, and about **20 GB of free disk** (6.8 GB of raw
logs and about 4 GB of parsed tables). Nothing large is in git: the data is downloaded and rebuilt locally.

```bash
# 1. Clone and open
git clone git@github.com:vedantcpatel/pokemon.git
cd pokemon                      # or open pokemon.Rproj in RStudio and use its Terminal tab

# 2. Python packages (parser, derived data, neural models) and their dependencies
pip install -e ".[stream,refdata,dev,nn]"     # the BT side alone needs only: pip install -e ".[stream]"
python -m pytest                # 36 tests on real battles in shared/tests/fixtures (~15 s)

# 3. Raw logs -> data/raw/  (936,352 battles, 18 files, 6.8 GB, from Hugging Face)
pip install huggingface_hub
python -m vgcparse download     # or `python -m vgcparse import-downloads` if the files are already in ~/Downloads

# 4. Parse -> data/processed/<format>/*.parquet   (~5 ms per battle per core; ~20 min with 4 workers)
python -m vgcparse extract "data/raw/*.json" --out data/processed --workers 4
python -m vgcparse summary data/processed          # battles per format, warning counts
```

After step 4 both sides have what they need. What the tables contain, the cleaning rules and the
train / validation / test split are described in [`shared/README.md`](shared/README.md).

### On a Mac

macOS has no `pip` command, and Homebrew's Python refuses system-wide installs
("externally-managed-environment"). Use a virtual environment inside the repo (`.venv/` is git-ignored):

```bash
brew install python                 # only if `python3 --version` is missing or older than 3.9
cd pokemon
python3 -m venv .venv
source .venv/bin/activate           # prompt shows (.venv); run this in every new terminal
pip install -e ".[stream,refdata,dev,nn]"
python -m pytest
```

With the venv active, every `pip` / `python` command above works unchanged. For step 3, the raw logs can
also be downloaded by hand from Hugging Face into `~/Downloads` and moved with `python -m vgcparse import-downloads`.
Use `--workers` no higher than the number of performance cores (e.g. 4 on an M1/M2 Air) in step 4.

## Setting up the neural side (`nn/`)

After steps 1 to 4:

```bash
# 5. Node packages for the damage calculator
cd nn/calc && npm install && cd ../..

# 6. Smogon usage statistics and dex pages -> nn/smogon/   (about 15 minutes and 1 GB)
Rscript nn/scripts/smogon_download.R nn/smogon

# 7. Fit the models -> nn/outputs/<regulation>/   (git-ignored; 3-4 hours per large regulation on a laptop CPU)
bash nn/scripts/run_nn.sh 2026regf        # one regulation; without an argument, the four in the results
```

```r
# 8. R packages for the results notebooks and the app (once)
install.packages(c("tidyverse", "arrow", "ggrepel", "patchwork", "Matrix", "glmnet", "rmarkdown", "knitr", "kableExtra", "tinytex"))
install.packages(c("shiny", "bslib", "DT", "plotly", "httr2", "processx"))
tinytex::install_tinytex()      # LaTeX, for the PDF of nn/analysis/nn_results.qmd

# 9. The app (the Pokémon, Teams and Meta pages work straight from the clone; the live pages need step 7)
shiny::runApp("nn/app")         # or open nn/app/app.R in RStudio and press Run App
```

The single commands behind step 7, what each model is, where the results are written and how the app's
prediction engine is built are in [`nn/README.md`](nn/README.md). The rendered results are in
`nn/analysis/nn_results.pdf`.

## Setting up the Bradley–Terry side (`bt/`)

The BT side needs only steps 1 to 4 (`data/processed/`) and R with Quarto. Its run order, from
`quarto render bt/model/model.qmd` to the manuscript and the app, is in [`bt/README.md`](bt/README.md).

## Data

`cameronangliss/vgc-battle-logs-sv` (MIT): 936,352 Gen-9 VGC doubles battles, Regulation D (2023) to
Regulation I (2026), Bo1 and Bo3 ladders plus tournament rooms, all with Open Team Sheets, scraped
from the Showdown replay database for the VGC-Bench paper (Angliss et al., AAMAS 2026).
Rated ladder games carry each player's Elo; tournament/unrated games do not.
