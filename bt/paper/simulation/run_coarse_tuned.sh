#!/bin/bash
# The strong scenario's games with the coarser 4 x 4 grid for the pair blocks and the same 5 strength penalties as the main runs.
S=${SIM_DIR:-sim}   # the scratch folder that holds the scenario folders
cd $S/sim_strong_coarse_tuned/analysis && Rscript model_ridge_only.R > fit.log 2>&1 && Rscript ../../truth_test_csv.R > truth_csv.txt 2>&1 && Rscript ../../team_rating_test.R > team_rating.txt 2>&1 && echo COARSE_DONE
