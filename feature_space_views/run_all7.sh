#!/usr/bin/env bash
# Main matrix: 7 SSL methods x {proposed, safe, standard, pure bank}. Resumable.
# Usage: bash run_all7.sh <proposed-condition> <seeds...>
set -u
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"; EPOCHS=20; PROP="$1"; shift
mkdir -p outputs/done outputs/logs
while pgrep -f "run_v4_pilot.sh" >/dev/null; do sleep 20; done
step () { local name="$1"; shift
  if [ -f "outputs/done/$name" ]; then echo "[skip] $name"; return 0; fi
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
ssl_eval () { local run="${1}_${2}_L3_sae_e${EPOCHS}_s${3}"
  step "ssl_$run" "$PY" -u pretrain_ssl.py --method "$1" --condition "$2" --seed "$3" --epochs $EPOCHS --name "$run"
  [ -f "outputs/done/ssl_$run" ] && step "eval_$run" "$PY" -u evaluate.py --run "$run"; }
for s in "$@"; do
  for m in simclr moco byol simsiam barlow vicreg dino; do
    for c in "$PROP" safe; do ssl_eval $m "$c" $s; done
  done
  if [ "$s" = 0 ]; then
    for m in simclr moco byol simsiam barlow vicreg dino; do
      for c in standard v3; do ssl_eval $m "$c" $s; done
    done
  fi
  step "analysis_s$s" "$PY" -u analysis.py --banks v1clean v2 --ref "$PROP" --skip-banks
done
echo "ALL7 DONE $(date)"
