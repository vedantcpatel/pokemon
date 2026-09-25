#!/usr/bin/env bash
# Refit every neural model and check for the given regulations, in dependency order, then render
# the results notebook.  Needs data/processed/ (steps 1-4 of "Getting started").  About 3-4 hours per
# large regulation on a laptop CPU; run one regulation at a time (each step needs 2-6 GB of memory).
#
#   bash scripts/run_nn.sh                      # the four regulations in the paper
#   bash scripts/run_nn.sh 2025regg 2025regh    # a subset
set -euo pipefail
cd "$(dirname "$0")/.."
regs=("$@")
[ ${#regs[@]} -eq 0 ] && regs=(2026regf 2025regg 2025regh 2025regi)
steps=(fit synergy bringlead bootstrap preview sets matchup turns checks forfeits seeds)
for reg in "${regs[@]}"; do
  for step in "${steps[@]}"; do
    echo "== $step $reg"
    python -m vgcnn "$step" --regulation "$reg" --out "outputs/nn/$reg"
  done
done
Rscript -e 'rmarkdown::render("analysis/nn_results.qmd")'
