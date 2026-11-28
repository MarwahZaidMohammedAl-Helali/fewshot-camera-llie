#!/bin/bash
# Dimma baseline on the same support pairs as the few-shot grid (draw 0). Each call works for at most ~105 minutes
# (BUDGET_MIN), then exits cleanly; call again to resume (model/optimiser checkpoint every 50 steps, per-image eval rows).
cd "$(dirname "$0")/../llie"; R=${LLIE_ROOT:-$HOME/llie}; P=${PYTHON:-python}; LOG=$R/results/fewshot_dimma.log
BUDGET=${BUDGET_MIN:-105}; T0=$(date +%s); mkdir -p $R/results
run() { left=$(( BUDGET - ($(date +%s) - T0) / 60 )); [ $left -lt 10 ] && { echo "out of time" >> $LOG; exit 0; }
        $P dimma_fs.py --budget $left "$@" 2>&1 | grep --line-buffered -v -i "gemm\|warn" >> $LOG; rc=${PIPESTATUS[0]}
        [ $rc -eq 3 ] && { echo "budget used, call again to resume" >> $LOG; exit 0; }; }
for K in 3 5; do
  run --support SICE-val-e1 --query SICE-test-e1 --K $K --seed 0 --steps 300 --qlimit 100
  run --support LSRW-Huawei --query LSRW-Huawei --K $K --seed 0 --steps 300
  run --support LSRW-Nikon --query LSRW-Nikon --K $K --seed 0 --steps 300
done
for spec in "SICE-val-e1 SICE-test-e1 100" "LSRW-Huawei LSRW-Huawei 0" "LSRW-Nikon LSRW-Nikon 0"; do sp=($spec)
  run --support ${sp[0]} --query ${sp[1]} --K 5 --seed 0 --steps 2000 --qlimit ${sp[2]}
done
echo ALLDONE >> $LOG
