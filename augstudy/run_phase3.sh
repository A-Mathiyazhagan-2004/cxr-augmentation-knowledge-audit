#!/usr/bin/env bash
# Phase 3: L0 feature-augmentation comparators (SimCLR, seed 0), then the NIH real-acquisition check on every
# seed-0 encoder. Runs after phase 2.
cd "$(dirname "$0")"
PY=${PY:-python}
EP=100
while pgrep -f "run_pilot.sh|run_phase2.sh" > /dev/null; do sleep 60; done
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
for c in fa-devries fa-mochi; do
  r="simclr_${c}_L3_sae_e${EP}_s0"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method simclr --condition "$c" --seed 0 --epochs "$EP" --name "$r"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"
done
step acquisition "$PY" -u evaluate_acquisition.py
echo "PHASE3 DONE $(date)"
