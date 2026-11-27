#!/usr/bin/env bash
# Clinically plausible variant: no flips at all (rotation +-20, crop 0.2-1, gamma), head predicts rot, crop, gamma, branch.
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
r=simclr_tavplaus_L3_sae_e20_s0
step "ssl_$r" "$PY" -u pretrain_ssl.py --method simclr --seed 0 --epochs 20 --name "$r" --condition tav --tav-pflip 0 --aux rot,crop,gamma,branch
[ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"
[ -f "outputs/done/eval_$r" ] && "$PY" -u evaluate_orient.py --runs "$r" moco_standard_L3_sae_e20_s0 moco_safe_L3_sae_e20_s0
echo "NOFLIP DONE $(date)"
