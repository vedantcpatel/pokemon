#!/bin/bash
# Runs run_one.sh for each line of jobs.txt, P at a time (default 2; each evaluation of a 150,000-game replicate
# takes about 6 GB of memory). Progress and failures go to batch.log.
cd "$(dirname "$0")"
date -u > batch.log
cat jobs.txt | xargs -P ${P:-2} -L 1 bash -c 'bash run_one.sh $0 $1 >> batch.log 2>&1 || echo "FAILED $0 $1" >> batch.log'
echo "ALL DONE" >> batch.log; date -u >> batch.log
