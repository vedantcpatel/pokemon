#!/bin/bash
# DEC-5: weak and null scenarios refitted with the finer penalty grid (7 x 7), then the same tests as before.
S=${SIM_DIR:-sim}   # the scratch folder that holds the scenario folders
for f in weak null; do
  (cd $S/sim_${f}_fine/analysis && Rscript model_ridge_only.R > fit.log 2>&1 && Rscript ../../truth_test_csv.R > truth_csv.txt 2>&1 && Rscript ../../team_rating_test.R > team_rating.txt 2>&1) &
done
wait
(cd $S/sim_weak_fine/analysis && Rscript ../../seed_test.R > seed.txt 2>&1)
echo ALL_DONE
