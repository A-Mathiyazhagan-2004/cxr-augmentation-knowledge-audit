#!/usr/bin/env bash
# Pilot, seed 0, SimCLR: transform-aware views (rotation, crop, flip, gamma -> bank region mixing)
#   tav      : + auxiliary head predicting each view's own rot/crop/gamma/flip and region members
#   tavnoaux : same views, no auxiliary head (isolates the effect of the head)
# Decision rule fixed in advance: tav must beat tavnoaux AND standard on BOTH validation and test AUROC
# (SimCLR standard s0: test 0.865, val 0.891); then roll out to MoCo and BYOL before 7 x 3 seeds.
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
run () { local m="$1" tag="$2"; shift 2; local r="${m}_${tag}_L3_sae_e20_s0"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --seed 0 --epochs 20 --name "$r" "$@"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
run simclr tav --condition tav
run simclr tavnoaux --condition tav --aux none
echo "PILOT DONE $(date)"
