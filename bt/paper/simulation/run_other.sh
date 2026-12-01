#!/bin/bash
S=${SIM_DIR:-sim}   # the scratch folder that holds the scenario folders
H=${CHECKS_DIR:-code/roster/checks}   # the folder that holds run_scenario.sh
bash $H/run_scenario.sh $S/sim_other 60000 4 0.25 0.35 1500 > $S/other.log 2>&1
cd $S/sim_other/analysis
sed -i 's/^restricted <- character(0) .*/restricted <- c("Mon03", "Mon09", "Mon15", "Mon22")/; s/^max_restricted <- Inf .*/max_restricted <- 1/' roster.qmd
grep -n "^restricted <-\|^max_restricted <-\|^min_together <-" roster.qmd
Rscript ../../rules_test.R > rules.txt 2>&1
echo ALL_DONE
