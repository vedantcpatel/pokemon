# The app

A Shiny app that puts the project's models in front of players.

| page | what it answers | where the numbers come from |
|---|---|---|
| **Matchup** | How likely is my team to beat this one, and why? | the final model (ridge + trees + network, stacked) on the two pasted sheets; both seats averaged |
| **Team preview** | What will they bring and lead? Which two should I lead? | model 3 (bring / lead prediction) and a model of the result given both leads |
| **My team** | Which common teams are bad for me? What single change helps? | the final model against the most played recent teams |
| **Pokémon** | Best sets, what each item / tera / move is worth, partners, best and worst opponents | tables from the games and the fitted models |
| **Teams** | The most played teams, their record and how they fare against the field | games + the final model |
| **Meta** | Strength against usage, archetype against archetype, risers and fallers, lead pairs | games + model 1 ratings |
| **Replay** | Win probability turn by turn for one replay | model 6 (state at the start of each turn) |

## Running it

```r
install.packages(c("shiny", "bslib", "DT", "plotly", "ggrepel", "httr2", "processx", "tidyverse"))   # once
shiny::runApp("nn/app")                                                                                 # from the repository root
```

In RStudio: open `nn/app/app.R` and press **Run App**.

The Pokémon, Teams, Meta and About pages need nothing else: they read the small tables in
`nn/app/data/<regulation>/`, which are in the repository.

The Matchup, Team preview, My team and Replay pages ask the **prediction engine**, a small Python
service around the saved models. The app starts it by itself if it finds python (with this package and
`torch`, `lightgbm`, `scikit-learn` installed: `pip install -e ".[nn]"`) and the engine files in
`nn/outputs/<regulation>/engine/` and `nn/outputs/<regulation>/best/`. To start it by hand:

```bash
python -m vgcnn serve --regulation 2026regf --out nn/outputs/2026regf      # http://127.0.0.1:8765
```

Environment variables: `VGC_PYTHON` (which python the app starts), `VGC_ENGINE_URL` (default
`http://127.0.0.1:8765`), `VGC_ENGINE_AUTOSTART=0` (never start it).

## Rebuilding its inputs

```bash
python -m vgcnn engine  --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon --build   # freeze the saved best model for live use, then check it
python -m vgcnn appdata --regulation 2026regf --out nn/outputs/2026regf                            # nn/app/data/2026regf/*.csv, the field, the lead model
```

`engine --build` needs the Smogon statistics (`nn/scripts/smogon_download.R`) and node (`npm install` in
`nn/calc/`) once: it reruns the damage calculator on the same units as the fitted models and stores the
table, so the running engine needs neither. It then pushes 2,000 real test games through the engine
as if they were new pairings and reports the largest difference from the saved summaries and
predictions (`nn/outputs/<regulation>/engine/check.json`).

`appdata` needs the outputs of `fit`, `bootstrap`, `bringlead`, `preview`, `best` and `rankings` for the
regulation. With the engine present it also fits the lead model and scores the top teams against the
field.

## What to keep in mind when reading it

* From the sheets alone the final model is right about 57 % of the time on held-out games, so most
  pairings come out between 40 % and 60 %. It is calibrated: a 60 % prediction wins about 60 %.
* "Win probability points" on the plots are log-odds converted near an even game (0.1 log-odds is about
  2.5 points).
* Ratings, set values and partner tables describe the teams that used a choice on the ladder. They are
  associations, not experiments: strong players pick strong things.
* Lead advice comes from a model fitted to the leads of every game. Leads are always visible, so it does
  not suffer from the reveal problem; `nn/app/data/<regulation>/lead_check.csv` shows how players did on
  held-out games by where the advisor ranked the lead they chose.
* No claim is made about which four to bring: a brought Pokémon is only recorded once it comes in, and
  the side that reveals fewer usually won, so that effect cannot be estimated without bias. The page
  shows what players usually bring and which of your Pokémon match up best into the opponent's likely four.
* The swap search only tries sets that people play. A large gain from an unusual change deserves
  suspicion: the model is least reliable away from common teams.
