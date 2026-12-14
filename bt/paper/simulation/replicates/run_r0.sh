#!/bin/bash
# Evaluate the original (published) fits with rep_eval.R as replicate 0, on copies so the originals are untouched.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
REP="$(cd "$(dirname "$0")" && pwd)"; SIM="$(dirname "$REP")"
mkdir -p "$REP/results"
for pair in "strong:sim_strong_tuned" "weak:sim_weak_tuned" "null:sim_null_tuned" "strongcoarse:sim_strong_coarse_tuned"; do
  tag=${pair%%:*}; src=$SIM/${pair#*:}; D=$REP/work/${tag}_r0
  rm -rf "$D"; mkdir -p "$D/output"; cp -r "$src/analysis" "$D/"; cp -r "$src/output/bt_model" "$src/output/roster" "$D/output/"
  cp "$src/truth.rds" "$src/pokemon.Rproj" "$D/" 2>/dev/null; touch "$D/pokemon.Rproj"
  (cd "$D/analysis" && Rscript "$REP/rep_eval.R" "${tag}_r0" "$REP/results" > eval.log 2>&1) || echo "FAILED $tag r0"
  rm -f "$D/output/bt_model/prepared.rds" "$D/output/roster/posterior_draws.rds" "$D/output/bt_model/model_data.rds"
  echo "$tag r0 done"
done
