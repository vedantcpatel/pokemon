#!/bin/bash
# test_scenario.sh <scenario folder> [fit|nofit] [seed]: with "fit", first the fit (model_ridge_only.R); then
# truth_test_csv.R and team_rating_test.R, and with "seed" also seed_test.R, each run from <folder>/analysis.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
d=$1; cd "$d/analysis" || exit 1
if [ "$2" = fit ]; then Rscript model_ridge_only.R > fit.log 2>&1 || { echo "FIT FAILED $d"; exit 1; }; fi
st=0
Rscript "$HERE/truth_test_csv.R" > truth_csv.txt 2>&1 || { echo "TRUTH FAILED $d"; st=1; }
Rscript "$HERE/team_rating_test.R" > team_rating.txt 2>&1 || { echo "RATING FAILED $d"; st=1; }
if [ "$3" = seed ]; then Rscript "$HERE/seed_test.R" > seed.txt 2>&1 || { echo "SEED FAILED $d"; st=1; }; fi
echo "$(date -u +%H:%M) done $d"
exit $st
