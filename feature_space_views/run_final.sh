#!/usr/bin/env bash
# Decisive experiment. Proposed = safe image aug + region-mixed, feature-cropped views of the loss-specific bank.
# Safe and proposed: 7 frameworks x 3 seeds (paired). Standard: 7 frameworks x seed 0. Then label-efficiency curves.
# Resumable: finished steps are marked in outputs/done/. Usage: bash run_final.sh
set -u
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"; E=20
mkdir -p outputs/done outputs/logs
step () { local name="$1"; shift
  if [ -f "outputs/done/$name" ]; then echo "[skip] $name"; return 0; fi
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
run () { local m="$1" tag="$2" s="$3"; shift 3; local r="${m}_${tag}_L3_sae_e${E}_s${s}"
  if [ -f "outputs/ssl/$r.pt" ] && [ ! -f "outputs/done/ssl_$r" ] && grep -q "$r" outputs/results/auroc.csv 2>/dev/null; then
    touch "outputs/done/ssl_$r" "outputs/done/eval_$r"; fi
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --seed "$s" --epochs $E --name "$r" "$@"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
M="simclr moco byol simsiam barlow vicreg dino"
# seed 0 completion (proposed + safe), then paired seeds 1 and 2
for s in 0 1 2; do for m in $M; do
  run $m "v3+safe" $s --condition v3+safe
  run $m safe $s --condition safe
done; done
# reference baseline: standard augmentation, seed 0
for m in $M; do run $m standard 0 --condition standard; done
# label-efficiency curves (10..600 labels per class), seed-0 models
step label_eff_s0 "$PY" -u label_efficiency.py --conditions safe "v3+safe" standard --seed 0 --repeats 10
"$PY" make_tables.py > outputs/logs/make_tables.log 2>&1
echo "FINAL DONE $(date)"
