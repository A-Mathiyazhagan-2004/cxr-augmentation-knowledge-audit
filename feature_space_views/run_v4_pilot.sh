#!/usr/bin/env bash
cd "$(dirname "$0")"
while pgrep -f "run_v3.sh pilot" >/dev/null; do sleep 20; done
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
for b in 0.5 0.25; do
  run="simclr_v4b${b}_L3_sae_e20_s0"
  echo "[$(date "+%F %T")] START $run"
  if $PY -u pretrain_ssl.py --method simclr --condition v4 --beta-max $b --epochs 20 --seed 0 --name $run > outputs/logs/ssl_$run.log 2>&1 && \
     $PY -u evaluate.py --run $run > outputs/logs/eval_$run.log 2>&1; then
     touch outputs/done/ssl_$run outputs/done/eval_$run; echo "[$(date "+%F %T")] DONE  eval_$run"
  else echo "[$(date "+%F %T")] FAIL  $run"; fi
done
echo "V4 PILOT DONE"
