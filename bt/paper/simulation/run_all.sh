#!/bin/bash
# run_all.sh: the simulation study of Section 6 (Section 5 and Supplementary Section S3 of the short version), from
# nothing to data/simulation/: the three worlds and their games, the fits with each penalty grid, the tests against
# the planted truth, the replicated study, the pooled-species check and the collected CSV files. Every step is seeded,
# so a rerun gives the same files. data/simulation/firth/ (firth_check.R) is a separate check (see README.md).
#
#   SIM_DIR=<scratch folder> MODEL_DIR=<folder with model.qmd and roster.qmd> P=<parallel replicates> bash run_all.sh
#
# Defaults: SIM_DIR=sim (relative to where it is started), MODEL_DIR=bt/model, P=2. DRY=1 prints the steps only.
# Needs R with the packages of model.qmd and roster.qmd, and python3. Memory: about 6 GB for each replicate of the
# 150,000-game worlds under evaluation, so P=2 suits a 16 GB machine. On 4 cores the whole run takes several hours.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
DATA="$(cd "$HERE/../data/simulation" && pwd)"
export MODEL_DIR="$(cd "${MODEL_DIR:-$HERE/../../model}" && pwd)"
S=${SIM_DIR:-sim}; mkdir -p "$S"; cd "$S"
run () { echo "+ $*"; [ -n "$DRY" ] || "$@"; }

# 1. The worlds and their games (strong 60,000 games, weak and none 150,000), fitted with model.qmd's 5 x 7 x 7 grid.
run bash "$HERE/run_scenario.sh" sim_strong_tuned 60000 1 0.25 0.35 100
run bash "$HERE/run_scenario.sh" sim_weak_tuned 150000 2 0.12 0.12 100
run bash "$HERE/run_scenario.sh" sim_null_tuned 150000 3 0.12 0 100

# 2. The same games with other grids: fine (7 x 7 pair grid, strength penalty fixed at 1e-4) and, for the strong
#    world, coarse_tuned (4 x 4 pair grid, the five strength penalties).
for w in strong weak null; do run bash "$HERE/make_variant.sh" $w fine; done
run bash "$HERE/make_variant.sh" strong coarse_tuned

# 3. Fits and tests; the seed test on the weak scenario's two fits.
run bash "$HERE/test_scenario.sh" sim_strong_tuned nofit
run bash "$HERE/test_scenario.sh" sim_weak_tuned nofit seed
run bash "$HERE/test_scenario.sh" sim_null_tuned nofit
for d in sim_strong_fine sim_strong_coarse_tuned sim_null_fine; do run bash "$HERE/test_scenario.sh" $d fit; done
run bash "$HERE/test_scenario.sh" sim_weak_fine fit seed

# 4. The replicated study: five new sets of games per world (replicates/jobs.txt), then the original sets as replicate 0.
run mkdir -p rep
run cp "$HERE"/replicates/run_one.sh "$HERE"/replicates/run_batch.sh "$HERE"/replicates/run_r0.sh \
  "$HERE"/replicates/rep_eval.R "$HERE"/replicates/simulate_games_rep.R "$HERE"/replicates/collect_replicates.R \
  "$HERE"/replicates/jobs.txt rep/
run env P=${P:-2} bash rep/run_batch.sh
if [ -z "$DRY" ] && grep -q FAILED rep/batch.log; then echo "a replicate failed: see $S/rep/batch.log"; exit 1; fi
run bash rep/run_r0.sh

# 5. The pooled-species and restricted-species check.
run bash "$HERE/run_other.sh"

# 6. Collect into data/simulation/ of the manuscript.
run Rscript "$HERE/collect.R" "$DATA"
run Rscript rep/collect_replicates.R rep "$DATA"
echo "run_all.sh finished"
