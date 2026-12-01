#!/bin/bash
cd "$(dirname "$0")"
date -u > batch.log
cat jobs.txt | xargs -P 4 -L 1 bash -c 'bash run_one.sh $0 $1 >> batch.log 2>&1 || echo "FAILED $0 $1" >> batch.log'
echo "ALL DONE" >> batch.log; date -u >> batch.log
