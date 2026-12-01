#!/bin/bash
# Re-runs rep_eval.R (memory-light representability check) for replicates whose evaluation was killed for lack of
# memory; their fits are kept in work/<tag>. One at a time, each started only when 6 GB are free.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
REP="$(cd "$(dirname "$0")" && pwd)"
for tag in "$@"; do
  D=$REP/work/$tag
  if [ -f "$REP/results/${tag}_fit.csv" ]; then echo "$tag already has a fit row"; continue; fi
  if [ ! -f "$D/output/bt_model/prepared.rds" ]; then echo "$tag: no kept fit, skipped"; continue; fi
  while [ "$(free -g | awk '/^Mem:/ {print $7}')" -lt 6 ]; do sleep 30; done
  echo "$(date -u +%H:%M) $tag evaluating"
  if (cd "$D/analysis" && Rscript "$REP/rep_eval.R" "$tag" "$REP/results" > eval2.log 2>&1); then
    rm -f "$D/output/bt_model/prepared.rds" "$D/output/roster/posterior_draws.rds" "$D/output/bt_model/model_data.rds"
    echo "$(date -u +%H:%M) $tag done"
  else echo "$(date -u +%H:%M) FAILED $tag (see $D/analysis/eval2.log)"; fi
done
