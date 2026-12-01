#!/bin/bash
# truth test for weak and null in parallel, then team rating and seed tests for weak
S=${SIM_DIR:-sim}   # the scratch folder that holds the scenario folders
(cd $S/sim_weak/analysis && Rscript ../../truth_test.R > truth.txt 2>&1) &
(cd $S/sim_null/analysis && Rscript ../../truth_test.R > truth.txt 2>&1) &
wait
(cd $S/sim_weak/analysis && Rscript ../../team_rating_test.R > team_rating.txt 2>&1) &
(cd $S/sim_null/analysis && Rscript ../../team_rating_test.R > team_rating.txt 2>&1) &
(cd $S/sim_weak/analysis && Rscript ../../seed_test.R > seed.txt 2>&1) &
(cd $S/sim_strong/analysis && Rscript ../../team_rating_test.R > team_rating.txt 2>&1) &
wait
echo ALL_DONE
