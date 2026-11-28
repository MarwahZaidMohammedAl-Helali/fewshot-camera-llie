#!/bin/bash
# Main few-shot grid: 3 backbones x K in {1,3,5} x 5 disjoint draws of support pairs x 3 target cameras = 135 runs.
# Config frozen on SICE validation scenes 1-30: all weights, 150 steps, lr 1e-4, crops of 256, L1 + 0.2 SSIM.
# Resumable: finished runs are skipped. Optional argument MAX = at most MAX new runs per call.
cd "$(dirname "$0")/../llie"; R=${LLIE_ROOT:-$HOME/llie}; MAX=${1:-9999}; N=0
P=${PYTHON:-python}; L=$R/results/fewshot_main.log; O=$R/results/fewshot; mkdir -p $O
for m in "cidnet HVI-CIDNet-LOLv1-wperc 2" "retinexformer LOL_v1 1" "ppformer LOL 1"; do
 for K in 1 3 5; do for s in 0 1 2 3 4; do
  for spec in "SICE-val-e1 SICE-test-e1 100" "LSRW-Huawei LSRW-Huawei 0" "LSRW-Nikon LSRW-Nikon 0"; do set -- $m; sp=($spec)
   out="$O/${1}_${sp[0]}_to_${sp[1]}_K${K}_s${s}_all_st150_an0.0_main.json"
   [ -f "$out" ] && continue
   [ $N -ge $MAX ] && { echo BATCHDONE >> $L; exit 0; }; N=$((N+1))
   $P fewshot.py --model $1 --ckpt $2 --bs $3 --support ${sp[0]} --query ${sp[1]} --qlimit ${sp[2]} --K $K --seed $s --tag _main 2>&1 | grep -E "FEWSHOT|Error" >> $L
  done; done; done; done
echo ALLDONE >> $L; $P summarize_fs.py
