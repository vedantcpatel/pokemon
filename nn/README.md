# nn/: the neural side

Jacob You's part of the repository: models that predict the winner from the two open team sheets, the
paper that reports them, and a Shiny app built on the final model. Everything here reads the battle
tables in `data/processed/` and the reference tables in `data/reference/` at the repository root, through
the `vgcparse` and `vgcdata` packages in `shared/`.

| folder | what it holds | in git |
|---|---|---|
| `src/vgcnn/` | the Python package: sheet tensorisation, rating, synergy and bring / lead networks, the matchup summaries, the final stacked model, the scoring engine and its local service | yes |
| `tests/` | `test_vgcnn.py` (`python -m pytest nn/tests`; uses the fixtures in `shared/tests/fixtures/`) | yes |
| `scripts/` | `run_nn.sh` (the whole sequence), `smogon_download.R`, `toy_trees.py`, and the Bradley–Terry comparison and Bayesian starter (`bt_export.py`, `bt_comparison.R`, `bt_bayes.R`, `bt_bayes.stan`) | yes |
| `calc/` | Node scripts around the Smogon damage calculator (`npm install` inside `nn/calc/`) | yes (not `node_modules/`) |
| `paper/` | the paper: the main article and the Supplementary Material as LaTeX source with the built PDFs (`manuscript.pdf`, `supplement.pdf`); see `paper/README.md` | yes |
| `app/` | the Shiny app for players and the small tables it reads (`app/data/`); see `app/README.md` | yes |
| `data/reference/` | the Smogon dex page list and the relations labelled from the written analyses | yes |
| `docs/` | `bt-priors.md`: Bradley–Terry with informative priors from the same outside sources | yes |
| `outputs/<regulation>/` | fitted models, metrics, rating tables and the frozen engine written by `python -m vgcnn` | no, ignored |
| `smogon/` | Smogon's monthly statistics and dex pages from `smogon_download.R` | no, ignored |

## Setup

The shared steps (clone, `pip install -e ".[stream,refdata,dev,nn]"`, download and parse the logs) are in the
main [README](../README.md). On top of those, this side needs:

```bash
cd nn/calc && npm install && cd ../..                # the damage calculator
Rscript nn/scripts/smogon_download.R nn/smogon       # usage statistics and dex pages, about 15 minutes and 1 GB
bash nn/scripts/run_nn.sh 2026regf                   # every model for one regulation, 3-4 hours on a laptop CPU
```

and, in R, the packages listed in the main README for the scripts and the app. All commands are run
from the repository root; `--out` and `--smogon` take paths relative to it. On Windows run the `.sh`
scripts from Git Bash (RStudio's Terminal tab).

If the folders `outputs/nn/` and `smogon/` exist at the repository root from before the December 2026
reorganization, move them instead of refitting: `mv outputs/nn nn/outputs` and `mv smogon nn/smogon`.

## The commands

All commands pool the Bo1 and Bo3 files of one regulation and write to the `--out` folder
(git-ignored). Run them in this order; each takes ~10–60 min per large regulation on a laptop CPU.

```bash
python -m vgcnn fit       --regulation 2026regf --out nn/outputs/2026regf   # model 1 (+ baselines, ablation, Elo variant)
python -m vgcnn synergy   --regulation 2026regf --out nn/outputs/2026regf   # model 2, needs model_seed0.pt from fit
python -m vgcnn bringlead --regulation 2026regf --out nn/outputs/2026regf   # model 3
python -m vgcnn bootstrap --regulation 2026regf --out nn/outputs/2026regf   # rating intervals (20 refits)
python -m vgcnn preview   --regulation 2026regf --out nn/outputs/2026regf   # model 4, needs fit + bringlead
python -m vgcnn sets      --regulation 2026regf --out nn/outputs/2026regf   # best set per species, needs fit
python -m vgcnn matchup   --regulation 2026regf --out nn/outputs/2026regf   # model 5 + transitivity, needs fit
python -m vgcnn turns     --regulation 2026regf --out nn/outputs/2026regf   # model 6, needs fit and turns.parquet
python -m vgcnn checks    --regulation 2026regf --out nn/outputs/2026regf   # calibration, turn-model features; needs fit + turns
python -m vgcnn forfeits  --regulation 2026regf --out nn/outputs/2026regf   # model 1 on knock-out games only, needs fit
python -m vgcnn seeds     --regulation 2026regf --out nn/outputs/2026regf   # extra seeds for models 2, 4, 5; needs all above
python -m vgcnn blackbox  --regulation 2026regf --out nn/outputs/2026regf --search   # model 7: tune inputs and size (once)
python -m vgcnn blackbox  --regulation 2026regf --out nn/outputs/2026regf   # model 7 on the test games, needs fit
python -m vgcnn benchmark --regulation 2026regf --out nn/outputs/2026regf   # ridge / factorization machine / boosted trees vs model 1
python -m vgcnn benchmark --regulation 2026regf --out nn/outputs/2026regf --gbdt-parts   # where the trees' gain comes from
python -m vgcnn benchmark --regulation 2026regf --out nn/outputs/2026regf --simulate     # simulation with known interactions
python -m vgcnn knowledge --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon   # matchup study + model 8
python -m vgcnn best      --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon   # best models, saved in best/
python -m vgcnn btprior   --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon   # Bradley-Terry with informative priors
python -m vgcnn btprior   --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon --export   # its inputs, for a Bayesian fit
python -m vgcnn example   --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon   # one game taken apart; needs best/
python -m vgcnn ridgeparts --regulation 2026regf --out nn/outputs/2026regf                     # what each ridge block adds; needs best/
python -m vgcnn calibration --regulation 2026regf --out nn/outputs/2026regf                    # calibration of the saved best models
python -m vgcnn leak      --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon   # why brought Pokémon are not inputs
python -m vgcnn rankings  --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon   # species, set, counter and team rankings
python nn/scripts/toy_trees.py nn/outputs/2026regf                                                  # three small trees for the notebook's figure
python -m vgcnn engine    --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon --build   # freeze best/ for live scoring; check it
python -m vgcnn appdata   --regulation 2026regf --out nn/outputs/2026regf                      # the app's tables (nn/app/data/2026regf/)
python -m vgcnn serve     --regulation 2026regf --out nn/outputs/2026regf                      # local prediction service for the app
```

The matchup study needs Smogon's statistics and node: `Rscript nn/scripts/smogon_download.R nn/smogon` (about
15 minutes and 1 GB) and `cd nn/calc && npm install`.

`bash nn/scripts/run_nn.sh` runs the whole sequence for the four regulations in the results;
`bash nn/scripts/run_nn.sh 2025regg` does one.

**The app** (`engine`, `appdata`, `serve`; `nn/app/`). `shiny::runApp("nn/app")` opens a Shiny app that puts the
models in front of players: the win probability of one pasted team sheet against another with what it is
made of; the opponent's likely four and leads and how each of your fifteen leads fares against them; your
team against the most played teams and the single changes that help most; per-Pokémon pages (sets, what
each item / tera / move is worth, partners, best and worst opponents); the most played teams; the
metagame (strength against usage, archetype against archetype, risers and fallers); and a replay's win
probability turn by turn. `engine --build` freezes everything the batch pipeline derives from the training
games (vocabulary, kept columns, damage-calculator units and their damage table, Smogon tables, fill-in
values, the two cross-fitted bring/lead models) into `nn/outputs/<reg>/engine/`, so a new pairing is
scored in a fraction of a second with the saved models and no game data, Smogon files or node; it then
rescored 2,000 real test games as if they were new pairings and reports the largest difference from the
saved summaries and predictions. `appdata` writes the tables the app reads and, with the engine, fits the
lead model (the result given both leads, beyond the sheets) and checks its advice on held-out games.
`serve` is the local JSON service the app calls. Details and caveats: `nn/app/README.md`.

**Model 1 — additive ratings** (`fit`). Every Pokémon on a sheet is scored by one shared network from
its species, item, ability, moves, tera type, base stats and types; a team's strength is the sum of
its six scores; P(A wins) = sigmoid(s(A) − s(B) + side term). The per-Pokémon score is the rating
(log-odds per team slot, 0 = the average slot). Also fits the baselines on the same test games (side
rate, Elo only, ridge logistic on species, team memorisation), a species-only ablation, and a
variant with an Elo term evaluated on the rated games. Writes `metrics.json`, `species_ratings.csv`,
`species_ratings_elo.csv`, `config_ratings.csv`, `team_ratings.csv`, `model_seed<k>.pt`.

**Model 2 — synergy and matchups** (`synergy`). Model 1 is frozen and a set network over the six
Pokémon adds g(team) (DeepSets, then self-attention); a third variant adds a low-rank antisymmetric
matchup term u(A)·v(B) − u(B)·v(A). Reports the log-loss gain over model 1 with a series-clustered
interval and the share of team-strength variance that is additive. Writes `synergy_metrics.json`,
`team_ratings_synergy.csv` (strength = additive + synergy), `pair_synergy.csv`.

**Model 3 — bring / lead** (`bringlead`). Given both sheets, predicts which 4 of 6 a player brings
and which 2 lead (softmax over the 15 possible sets each), against the "bring your most-brought
species" baseline. Writes `bringlead_metrics.json` and `species_bring.csv` (how much each species'
predicted bring probability depends on the opponent).

**Model 4 — after team preview** (`preview`). Model 1 plus each Pokémon's team-preview status (lead /
brought / benched), fitted once with the leads only (always visible, all games) and once with the
full bring (games where both players' four were revealed), each compared with model 1 on the same
test games. Each player's actual choice is then scored against model 3's most likely choice and the
best of the 90 legal choices, overall and by the player's Elo. Writes `preview_metrics.json`,
`preview_species.csv` (value of each species when leading / brought / benched), `preview_decisions.csv`.

**Sets** (`sets`). For every species with 2,000+ team slots, compares the most-used configuration with
the best-rated configuration played 30+ times and with the best one found by searching the items,
abilities, tera types and moves seen on that species. Writes `set_recommendations.csv`.

**Model 5 — team versus team** (`matchup`). The additive ratings plus a term in which every Pokémon on
one sheet attends to every Pokémon on the other (and its own team) before scoring: the most the two
sheets can predict. Also the transitivity checks: observed head-to-head results among the most-played
sheets split into one-strength-per-sheet and cyclic parts, tested against sampling noise, and the
same split of model 5's predicted matchup matrix. Writes `matchup_metrics.json`.

**Model 6 — turn by turn** (`turns`). Win probability from the state at the start of each turn:
each Pokémon's HP, status, boosts, whether it is active, fainted or not yet revealed, and whether it
has terastallized; weather, terrain, Trick Room, Gravity and side conditions; plus both sheets.
Compared turn by turn with the sheets-only model and the "more Pokémon left wins" rule. Writes
`turn_metrics.json`, `turn_by_turn.csv`, `win_probability_examples.csv`.

**Model 7 — black box** (`blackbox`). No rating per Pokémon: each Pokémon is embedded, a team is the
mean of its six, and an MLP maps both teams (and optionally the players' Elo, their record in earlier
games and the score in a Bo3 series) straight to the outcome. `--search` runs a staged search over
inputs, pooling, depth, width, dropout and embedding size on one regulation's validation games and
saves the winners to `nn/outputs/blackbox_configs.json` (`blackbox_search.csv` has every run); without
it, the winners are fitted with three seeds and compared with model 1 on the test games. Writes
`blackbox_metrics.json`, `blackbox_test_predictions.csv`, `series_effect.csv`.

**Benchmark and simulation** (`benchmark`). The standard alternatives on the same tokens and split:
ridge logistic regression (species, every token, conjunctions, plus species pairs within a team and
species-vs-species terms across teams), factorization machines, and LightGBM boosted trees (on the
difference, and on both teams side by side), with paired intervals against model 1 and an equal-weight
average of three model kinds; `--gbdt-parts` refits the trees restricted to additive / within-team /
unrestricted; `--simulate` draws outcomes on the real sheets from a known additive + synergy or counter
truth (dense or concentrated in common pairs) and scores every model against it. Writes
`benchmark.csv`, `benchmark_counters.csv`, `benchmark_test_predictions.csv`, `benchmark_gbdt_parts.csv`,
`benchmark_simulation.csv`.

**Comparison with Bradley–Terry** (`nn/scripts/bt_export.py`, `nn/scripts/bt_comparison.R`). Writes the
neural models' games and split in the layout of the Bradley–Terry notebook and reruns that notebook's model
(the 2 October 2026 version, which `bt_comparison.R` reads from git history; the current notebook is
`bt/model/model.qmd` and the script has not been ported to its interface)
functions unchanged on it, and saves the test predictions so both analyses are scored on the same games
(`bt_comparison_predictions.csv`, `bt_comparison_species_scores.csv`, `bt_comparison_summary.csv`).

**Matchup study and model 8** (`knowledge`). Outside knowledge about which Pokémon beat or suit which,
none of it estimated from our games: the Smogon damage calculator run on every pairing's actual sets
(`nn/calc/damage_table.mjs`, Smogon's most common spread per species), Smogon's monthly counter rates and
teammate lift from the months before the validation games (`nn/src/vgcnn/smogon.py`), hand-coded strategy
interactions (Intimidate, Fake Out, weather and terrain wars, Trick Room, redirection, ...), and who
beats / partners whom in Smogon's written VGC and Doubles analyses (labelled statements in
`nn/data/reference/smogon_text_relations.csv`; `nn/src/vgcnn/dex_text.py`). Each source gives every pairing of
the two teams a matchup value; a game gets 38 antisymmetric summaries (`nn/src/vgcnn/matchups.py`,
`nn/src/vgcnn/mechanics.py`). They are added to the token ridge model one source at a time
(`knowledge_ridge.csv`, `knowledge_coefficients.csv`, `knowledge_species_pairs.csv`), split into within-team synergy and cross-team matchups (`knowledge_synergy.csv`); summarised over the
two leads to measure the lead-vs-lead effect (`knowledge_leads.csv`); player terms test whether piloting
carries over to later games (`knowledge_piloting.csv`, `knowledge_players.csv`); and model 8 adds them,
plus a small network of each meeting's damage dealt and taken, speed order and Smogon and written
scores, to model 1 (`knowledge_model8.csv`, `knowledge_pair_surface.csv`).

**Best models** (`best`). The matchup summaries here also include the damage and speed tables redone
under each game's weather and terrain (`mechanics.field_features`) and the matchups weighted by model 3's
predicted bring and lead chances, cross-fitted on the training games (`nn/src/vgcnn/bringfeat.py`). Everything
that helped, in two versions: *with* additive Pokémon strengths
(ridge with tokens, conjunctions and species-pair terms; boosted trees on both sheets; model 1 + the
matchup summaries + learned pairing terms) and *without* (the same three kinds on the 38 matchup
summaries only, no term for any particular Pokémon). The three kinds are stacked by a logistic regression
on their validation log-odds, from the sheets alone and with player information (Elo, earlier record,
Bo3 score, a term per player). Everything fitted is saved in `best/` (ridge models as pickles, trees as
LightGBM text, networks as torch state dicts, stack weights and standardisation in `best_meta.json`,
the summaries in `best_summaries.parquet`, every game's predictions in `best_predictions.parquet`);
`--check-saved` reloads them and rescores every game. Writes `best_models.csv` and, where
`bt_comparison_predictions.csv` exists, `best_vs_bradley_terry.csv`. Ideas for giving the Bradley–Terry
model informative priors from the same sources: `nn/docs/bt-priors.md`; `btprior` fits that model at its
posterior mode on all games (`btprior.csv`, `btprior_species.csv`, `btprior_pairs.csv`,
`btprior_prior_terms.csv`, and `btprior_bt_games.csv` on the games `bt/model/model.qmd` covers), and
`--export` writes the species covariates and every pair's prior features to `bt_bayes/` for a fully
Bayesian fit; `nn/scripts/bt_bayes.stan` and `nn/scripts/bt_bayes.R` (cmdstanr) fit that model from those
files and `bt_games.csv` (`nn/scripts/bt_export.py`), with pathfinder, variational or NUTS. An interrupted `best` run resumes from the members it had finished (`best_partial/`).

**Taking the best model apart** (`example`, `ridgeparts`, `calibration`, `leak`, `rankings`; all read
`best/`). `example` splits one game's prediction into the three members and the stack, the ridge by block
and by column, the network by term with its 36 pairing values and learned pairing surface, the trees by
input group (TreeSHAP in both orders), and the predicted brings (`example/example_*.csv`). `ridgeparts`
refits the ridge without each block (`ridge_blocks.csv`); `calibration` bins predicted against observed
win rates with the calibration slope (`best_calibration.csv`); `leak` gives the win rate by how many
Pokémon a side revealed and what restricting the matchups to the actual leads or four would add
(`leak_reveal.csv`, `leak_actual_four.csv`); `rankings` writes the network's set and species ratings
beyond matchups, each common species' best and worst opponents from the ridge's cross-team terms, and
the most played team sheets' win probability against a field of test-period opponents, every summary
computed afresh for the new pairings (`rankings_sets.csv`, `rankings_species.csv`,
`rankings_counters.csv`, `rankings_teams.csv`).

**Checks** (`checks`, `forfeits`, `seeds`). Calibration of model 1, model 1 + Elo and the turn model
(binned observed vs predicted win rate, calibration slope, and the test log-loss after recalibrating
on the validation games); permutation importance of the turn model's state features; model 1 refitted
on knock-out games only, with the change in species ratings; and the synergy, team-vs-team and
leads-only models refitted with further seeds against model 1 with the same seed. Writes
`calibration.csv`, `checks_metrics.json`, `turn_features.csv`, `forfeit_metrics.json`,
`species_ratings_ko.csv`, `seed_metrics.json`.

**Intervals** (`bootstrap`). Refits model 1 on training sets resampled by Bo3 series and writes
`species_ratings_bootstrap.csv` with 90 % intervals for each species' rating and rank.
