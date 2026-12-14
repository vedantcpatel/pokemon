#!/bin/bash
# Simulates games with planted effects, fits model.qmd's ridge stage on them and copies roster.qmd next to the fit.
# usage: run_scenario.sh <new folder> <games> <seed> <sd of species effects> <sd of pair effects> <usage_floor>
# The new folder is a scratch copy of the repository in its old layout (pokemon.Rproj, analysis/, output/), where
# model.qmd and roster.qmd write to <folder>/output/. They are taken from MODEL_DIR (default: bt/model).
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR="$(cd "${MODEL_DIR:-$HERE/../../model}" && pwd)" || exit 1
R="$1"; mkdir -p "$R/analysis"; touch "$R/pokemon.Rproj"
Rscript "$HERE/simulate_games.R" "$R" "$2" "$3" "$4" "$5"
cd "$R/analysis"
Rscript -e 'knitr::purl("'"$MODEL_DIR"'/model.qmd", output = "model_purl.R", quiet = TRUE)' > /dev/null
python3 - <<PY
s = open('model_purl.R').read()
s = s[:s.index('effect_fit <- cached("effect_fit"')]          # stop before the Firth fit; roster.qmd does not need it
s = s.replace('usage_floor <- 100 ', 'usage_floor <- $6 ')
open('model_ridge_only.R', 'w').write(s)
PY
Rscript model_ridge_only.R
cp "$MODEL_DIR/roster.qmd" roster.qmd
