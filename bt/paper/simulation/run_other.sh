#!/bin/bash
# The pooled-species and restricted-species check (Supplementary Section S3): a world with the strong scenario's
# settings (world seed 4), a usage threshold of 1,500 sheets so that many species are pooled, and restricted species
# Mon03, Mon09, Mon15 and Mon22 with at most one per team set in roster.qmd. Writes sim_other/analysis/rules.txt,
# which collect.R turns into data/simulation/other/. MODEL_DIR as for run_scenario.sh.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
HERE="$(cd "$(dirname "$0")" && pwd)"
S=${SIM_DIR:-sim}; mkdir -p "$S"; cd "$S" || exit 1
bash "$HERE/run_scenario.sh" sim_other 60000 4 0.25 0.35 1500 > other.log 2>&1 || { echo "FIT FAILED sim_other"; exit 1; }
cd sim_other/analysis
sed 's/^restricted <- character(0) .*/restricted <- c("Mon03", "Mon09", "Mon15", "Mon22")/; s/^max_restricted <- Inf .*/max_restricted <- 1/' \
  roster.qmd > roster_rules.qmd && mv roster_rules.qmd roster.qmd
grep -n "^restricted <-\|^max_restricted <-\|^min_together <-" roster.qmd
Rscript "$HERE/rules_test.R" > rules.txt 2>&1 || { echo "RULES TEST FAILED"; exit 1; }
echo "$(date -u +%H:%M) done sim_other"
