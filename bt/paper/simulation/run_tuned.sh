#!/bin/bash
# The strength penalty chosen on the validation games too (5 x 7 x 7 grid), on the games of the three fine-grid scenarios.
S=${SIM_DIR:-sim}   # the scratch folder that holds the scenario folders
for f in strong weak null; do
  (cd $S/sim_${f}_tuned/analysis && Rscript model_ridge_only.R > fit.log 2>&1 && Rscript ../../truth_test_csv.R > truth_csv.txt 2>&1 && Rscript ../../team_rating_test.R > team_rating.txt 2>&1 && echo "$f done") &
done
wait
(cd $S/sim_weak_tuned/analysis && Rscript ../../seed_test.R > seed.txt 2>&1)
echo ALL_DONE
