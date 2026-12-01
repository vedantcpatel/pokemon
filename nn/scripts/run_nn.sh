#!/usr/bin/env bash
# Refit every neural model and check for the given regulations, in dependency order, then render
# the results notebook.  Needs data/processed/ (steps 1-4 of "Getting started").  About 3-4 hours per
# large regulation on a laptop CPU; run one regulation at a time (each step needs 2-6 GB of memory).
#
#   bash nn/scripts/run_nn.sh                      # the four regulations in the paper
#   bash nn/scripts/run_nn.sh 2025regg 2025regh    # a subset
set -euo pipefail
cd "$(dirname "$0")/../.."
regs=("$@")
[ ${#regs[@]} -eq 0 ] && regs=(2026regf 2025regg 2025regh 2025regi)
steps=(fit synergy bringlead bootstrap preview sets matchup turns checks forfeits seeds)
for reg in "${regs[@]}"; do
  for step in "${steps[@]}"; do
    echo "== $step $reg"
    python -m vgcnn "$step" --regulation "$reg" --out "nn/outputs/$reg"
  done
done
# model 7: tune once on 2026 F's validation games, then fit the chosen configurations everywhere
[ -f nn/outputs/blackbox_configs.json ] || python -m vgcnn blackbox --regulation 2026regf --out nn/outputs/2026regf --search
for reg in "${regs[@]}"; do
  echo "== blackbox $reg"
  python -m vgcnn blackbox --regulation "$reg" --out "nn/outputs/$reg"
done
# standard alternatives on two regulations, and the simulation on 2026 F
for reg in 2026regf 2025regg; do
  python -m vgcnn benchmark --regulation "$reg" --out "nn/outputs/$reg"
  python -m vgcnn benchmark --regulation "$reg" --out "nn/outputs/$reg" --gbdt-parts
done
python -m vgcnn benchmark --regulation 2026regf --out nn/outputs/2026regf --simulate
# the restricted Bradley-Terry model (the October version of the notebook now at bt/model/model.qmd, see
# nn/scripts/bt_comparison.R) refitted on the same split, for the comparison
python nn/scripts/bt_export.py 2026regf nn/outputs/2026regf/bt_games.csv
Rscript nn/scripts/bt_comparison.R nn/outputs/2026regf
# the matchup study and model 8 (needs `Rscript nn/scripts/smogon_download.R nn/smogon` and `npm install` in nn/calc/)
if [ -d nn/smogon/chaos ]; then
  for reg in "${regs[@]}"; do
    for step in knowledge best leak rankings; do
      echo "== $step $reg"
      python -m vgcnn "$step" --regulation "$reg" --out "nn/outputs/$reg" --smogon nn/smogon
    done
    python -m vgcnn ridgeparts --regulation "$reg" --out "nn/outputs/$reg"
    python -m vgcnn calibration --regulation "$reg" --out "nn/outputs/$reg"
  done
  # the worked example and the toy trees, on 2026 F
  python -m vgcnn example --regulation 2026regf --out nn/outputs/2026regf --smogon nn/smogon
  python nn/scripts/toy_trees.py nn/outputs/2026regf
  # the app: the saved best model frozen for live scoring, and the app's tables
  for reg in "${regs[@]}"; do
    python -m vgcnn engine --regulation "$reg" --out "nn/outputs/$reg" --smogon nn/smogon --build
    python -m vgcnn appdata --regulation "$reg" --out "nn/outputs/$reg"
  done
fi
# the notebook as PDF (needs tinytex and kableExtra) and HTML
Rscript -e 'rmarkdown::render("nn/analysis/nn_results.qmd", output_format = "all")'
