#!/bin/bash
# make_variant.sh <world: strong|weak|null> <variant: fine|coarse_tuned>
# The games of sim_<world>_tuned (copied, not redrawn), to be refitted with another penalty grid:
#   fine          strength penalty fixed at 1e-4, pair penalties {1, 3, 10, ..., 1000} x 1e-4 (7 x 7)
#   coarse_tuned  the five strength penalties of the tuned grid, pair penalties 4 x 4
# Run from the scratch folder (SIM_DIR) that holds sim_<world>_tuned; writes sim_<world>_fine or
# sim_<world>_coarse_tuned there. The fit itself is run by test_scenario.sh <folder> fit.
set -e
w=$1; v=$2; src=sim_${w}_tuned
case $v in
  fine)         dst=sim_${w}_fine;         main="0.0001"; pair="0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1";;
  coarse_tuned) dst=sim_${w}_coarse_tuned; main="0.0001, 0.0003, 0.001, 0.003, 0.01"; pair="0.0001, 0.001, 0.01, 0.1";;
  *) echo "variant must be fine or coarse_tuned"; exit 1;;
esac
rm -rf "$dst"; mkdir -p "$dst/analysis" "$dst/output/bt_model"; touch "$dst/pokemon.Rproj"
cp "$src/truth.rds" "$dst/"; cp "$src/output/bt_model/model_data.rds" "$dst/output/bt_model/"
cp "$src/analysis/roster.qmd" "$dst/analysis/"
sed "s/^ridge_grid <- .*/ridge_grid <- expand.grid(main = c($main), within = c($pair), cross = c($pair))/" \
  "$src/analysis/model_ridge_only.R" > "$dst/analysis/model_ridge_only.R"
grep -n "^ridge_grid" "$dst/analysis/model_ridge_only.R"
