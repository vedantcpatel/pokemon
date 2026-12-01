#!/bin/bash
# weak and null scenarios: the coarser 4 x 4 pair grid with the 5 strength penalties, only to compare the selected penalties
S=${SIM_DIR:-sim}   # the scratch folder that holds the scenario folders
for f in weak null; do (cd $S/sim_${f}_coarse_tuned/analysis && Rscript model_ridge_only.R > fit.log 2>&1 && echo "$f coarse done") & done
wait; echo ALL_DONE
