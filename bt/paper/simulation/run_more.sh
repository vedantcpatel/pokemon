#!/bin/bash
S=${SIM_DIR:-sim}   # the scratch folder that holds the scenario folders
(cd $S/sim_strong_fine/analysis && Rscript model_ridge_only.R > fit.log 2>&1 && Rscript ../../truth_test_csv.R > truth.txt 2>&1 && Rscript ../../team_rating_test.R > team_rating.txt 2>&1) &
for f in strong weak null; do (cd $S/sim_$f/analysis && Rscript ../../truth_test_csv.R > truth_csv.txt 2>&1) & done
wait
echo ALL_DONE
