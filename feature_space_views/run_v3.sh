#!/usr/bin/env bash
# v3 driver (resumable). Usage: bash run_v3.sh <phase>   phase = pilot | all
set -u
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
EPOCHS=20
mkdir -p outputs/done outputs/logs
step () { local name="$1"; shift
  if [ -f "outputs/done/$name" ]; then echo "[skip] $name"; return 0; fi
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -5 "outputs/logs/$name.log"; fi; }
ssl_eval () { local run="${1}_${2}_L3_sae_e${EPOCHS}_s${3}"
  step "ssl_$run" "$PY" -u pretrain_ssl.py --method "$1" --condition "$2" --seed "$3" --epochs $EPOCHS --name "$run"
  [ -f "outputs/done/ssl_$run" ] && step "eval_$run" "$PY" -u evaluate.py --run "$run"; }
if [ "$1" = pilot ]; then
  for c in v3 safe v2 v3+safe; do ssl_eval simclr $c 0; done
else
  for m in simclr moco byol barlow dino vicreg simsiam; do
    for c in v3 safe standard v2 v3+safe; do ssl_eval $m $c 0; done
  done
fi
echo "PHASE $1 DONE $(date)"
