#!/usr/bin/env bash
# Pilot, seed 0: enh (enhancement views only), eas0 (enh + bank mixing, no suppression),
# eas (enh + bank mixing + agreement-guided suppression, beta 0.5). Decision rule fixed in advance:
# continue only if eas beats safe on BOTH validation and test AUROC for at least 2 of 3 frameworks.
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
for m in simclr moco byol; do
  run $m eas --condition eas --supp-beta 0.5
  run $m eas0 --condition eas --supp-beta 0
  run $m enh --condition enh
done
echo "PILOT DONE $(date)"
