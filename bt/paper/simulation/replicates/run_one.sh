#!/bin/bash
# One replicate: the published world of <scenario> with new games (games seed 1000 * world seed + r), fitted with the
# paper's 5 x 7 x 7 grid and evaluated by rep_eval.R; for the strong scenario the same games are also fitted with the
# coarser 4 x 4 pair grid. Large files are deleted afterwards; the results go to results/.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
REP="$(cd "$(dirname "$0")" && pwd)"; SIM="$(dirname "$REP")"
if [ "$2" -gt 5 ]; then echo "$1 $2 skipped (5 new replicates per world)"; exit 0; fi
scen=$1; r=$2
case $scen in
  strong) n=60000;  seed=1; msd=0.25; psd=0.35;;
  weak)   n=150000; seed=2; msd=0.12; psd=0.12;;
  null)   n=150000; seed=3; msd=0.12; psd=0;;
esac
gseed=$((1000 * seed + r))
fit_eval () {   # folder, model script, tag
  cd "$1/analysis"
  cp "$SIM/sim_strong_tuned/analysis/roster.qmd" roster.qmd
  cp "$2" model_ridge_only.R
  Rscript model_ridge_only.R > fit.log 2>&1
  Rscript "$REP/rep_eval.R" "$3" "$REP/results" > eval.log 2>&1
  rm -f ../output/bt_model/prepared.rds ../output/roster/posterior_draws.rds
}
D=$REP/work/${scen}_r$r; rm -rf "$D"; mkdir -p "$D/analysis"; touch "$D/pokemon.Rproj"
Rscript "$REP/simulate_games_rep.R" "$D" $n $seed $msd $psd $gseed > "$D/sim.log" 2>&1
if [ "$scen" = strong ]; then
  C=$REP/work/strongcoarse_r$r; rm -rf "$C"; mkdir -p "$C/analysis" "$C/output/bt_model"; touch "$C/pokemon.Rproj"
  cp "$D/output/bt_model/model_data.rds" "$C/output/bt_model/"; cp "$D/truth.rds" "$C/"
fi
fit_eval "$D" "$SIM/sim_strong_tuned/analysis/model_ridge_only.R" "${scen}_r$r"
rm -f "$D/output/bt_model/model_data.rds"
if [ "$scen" = strong ]; then
  fit_eval "$C" "$SIM/sim_strong_coarse_tuned/analysis/model_ridge_only.R" "strongcoarse_r$r"
  rm -f "$C/output/bt_model/model_data.rds"
fi
echo "$scen $r done"
