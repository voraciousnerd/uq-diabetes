#!/bin/bash
# Follow-up to pipeline_v3: E06 failed once because the GPU-only latency call had no CUDA (fixed in run_exp_dl.py).
# Trains the remaining E06 seeds on CPU, evaluates E06, then re-runs E07 on the idle runtime (BNN weights now exist).
# Usage: bash pipeline_e06.sh <data_dir> <drive_root>
DATA=$1; ROOT=$2; R=$ROOT/runs; CODE=$ROOT/code; PL=$R/PIPELINE_v3.log
cd $CODE
step () { local name=$1 log=$2; shift 2; echo "$(date -u '+%F %T') START $name" >> $PL; "$@" >> $log 2>&1; local rc=$?; echo "$(date -u '+%F %T') END   $name  exit=$rc" >> $PL; }
# wait until pipeline_v3.sh has ended (its remaining steps are the partial E06_eval and an E07 re-run)
while ps -eo cmd | grep -E '^bash .*pipeline_v3\.sh' | grep -v grep > /dev/null; do sleep 20; done
L=$(python -c "import json;print(json.load(open('$R/E01_baseline/dl/L_selection.json'))['selected'])")
echo "$(date -u '+%F %T') ===== pipeline_e06 started (pid $$), CPU runtime =====" >> $PL
step E06_train  $R/E06_seeds/logs/run_exp_dl.log  python -u run_exp_dl.py $DATA $R E06_seeds $L
step E06_eval   $R/E06_seeds/logs/run_eval.log    python -u run_eval.py $DATA $R/E06_seeds
step E07_final  $R/E07_latency/logs/run_e07.log   python -u run_e07.py $DATA $R
echo "$(date -u '+%F %T') ===== pipeline_e06 DONE =====" >> $PL

