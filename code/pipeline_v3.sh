#!/bin/bash
# Remaining work after the twin-v3 change, strictly sequential (2 vCPU; no step competes with another).
# Every step logs to its own runs/<exp>/logs/*.log; this script logs start/end/exit code of each step to runs/PIPELINE_v3.log.
# Usage: bash pipeline_v3.sh <data_dir> <drive_root>
DATA=$1; ROOT=$2; R=$ROOT/runs; CODE=$ROOT/code; PL=$R/PIPELINE_v3.log
cd $CODE
step () {   # step <name> <logfile> <command...>
  local name=$1 log=$2; shift 2
  echo "$(date -u '+%F %T') START $name" >> $PL
  "$@" >> $log 2>&1; local rc=$?
  echo "$(date -u '+%F %T') END   $name  exit=$rc" >> $PL
}
echo "$(date -u '+%F %T') ===== pipeline_v3 started (pid $$) =====" >> $PL
# 0. wait for the E01 twin-v3 identification launched by cell 4b
while pgrep -f "fit_twins.py $DATA $R/E01_baseline" > /dev/null; do sleep 60; done
n=$(ls $R/E01_baseline/twin/*.json 2>/dev/null | wc -l); echo "$(date -u '+%F %T') E01 twin v3 files: $n/12" >> $PL
if [ "$n" -ne 12 ]; then echo "ABORT: E01 twin incomplete" >> $PL; exit 1; fi
L=$(python -c "import json;print(json.load(open('$R/E01_baseline/dl/L_selection.json'))['selected'])")
mkdir -p $R/E02_future_inputs/logs $R/E05_twin_onestep/logs $R/E04_conformal/logs $R/E06_seeds/logs $R/E07_latency/logs
# 1. E01 evaluation + hypoglycaemia analysis (twin v3)
step E01_eval   $R/E01_baseline/logs/run_eval.log  python -u run_eval.py $DATA $R/E01_baseline
step E01_hypo   $R/E01_baseline/logs/run_hypo.log  python -u run_hypo.py $DATA $R/E01_baseline
# 2. E02: v3 twin forecasts with the logged future inputs (no refit), evaluation
step E02_twin   $R/E02_future_inputs/logs/fit_twins.log python -u fit_twins.py $DATA $R/E02_future_inputs 2 --params_from $R/E01_baseline/twin --oracle
step E02_eval   $R/E02_future_inputs/logs/run_eval.log  python -u run_eval.py $DATA $R/E02_future_inputs
step E02_hypo   $R/E02_future_inputs/logs/run_hypo.log  python -u run_hypo.py $DATA $R/E02_future_inputs
# 3. E05: v3 identification by one-step likelihood only (EKF), scored against the E01 baselines (same origins)
step E05_twin   $R/E05_twin_onestep/logs/fit_twins.log  python -u fit_twins.py $DATA $R/E05_twin_onestep 2 --w_ms 0 --kinds EKF
step E05_eval   $R/E05_twin_onestep/logs/run_eval.log   python -u run_eval.py $DATA $R/E05_twin_onestep $R/E05_twin_onestep/twin EKF $R/E01_baseline/dl
step E05_hypo   $R/E05_twin_onestep/logs/run_hypo.log   python -u run_hypo.py $DATA $R/E05_twin_onestep EKF $R/E01_baseline/dl
# 4. E03 evaluation (DL sensitivity, no twins), E04 conformal variants on the E01 predictions
step E03_eval   $R/E03_sensitivity/logs/run_eval.log   python -u run_eval.py $DATA $R/E03_sensitivity
step E04        $R/E04_conformal/logs/run_e04.log      python -u run_e04.py $DATA $R/E01_baseline $R/E04_conformal
# 5. E07 latency on the (now idle) runtime, then E06 extra seeds (longest, CPU), then E07 again if the BNN weights appeared
step E07        $R/E07_latency/logs/run_e07.log        python -u run_e07.py $DATA $R
step E06        $R/E06_seeds/logs/run_exp_dl.log       python -u run_exp_dl.py $DATA $R E06_seeds $L
step E06_eval   $R/E06_seeds/logs/run_eval.log         python -u run_eval.py $DATA $R/E06_seeds
step E07_rerun  $R/E07_latency/logs/run_e07.log        python -u run_e07.py $DATA $R
echo "$(date -u '+%F %T') ===== pipeline_v3 DONE =====" >> $PL

