#!/usr/bin/env bash
# Final method (clinically-safe paper): clinically plausible views (rotation +-20, crop 0.2-1, gamma; NO flips,
# no colour jitter, no blur) -> bank region mixing -> auxiliary head (rot, crop, gamma, branch), lambda 0.5.
# Order: seed 0 for all 7 frameworks, SimCLR ablations, then seeds 1-2.
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
run () { local m="$1" tag="$2" s="$3"; shift 3; local r="${m}_${tag}_L3_sae_e20_s${s}"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --seed "$s" --epochs 20 --name "$r" --condition tav --tav-pflip 0 "$@"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
M="simclr moco byol simsiam barlow vicreg dino"
for m in $M; do run $m tavplaus 0 --aux rot,crop,gamma,branch; done
# ablations (SimCLR, seed 0); the with-flip variant (simclr_tav) already exists
run simclr plaus-noaux    0 --aux none
run simclr plaus-nobank   0 --aux rot,crop,gamma --exclude cosine,ssim,nmi,epi
run simclr plaus-nobranch 0 --aux rot,crop,gamma
run simclr plaus-norot    0 --aux crop,gamma,branch
for s in 1 2; do for m in $M; do run $m tavplaus $s --aux rot,crop,gamma,branch; done; done
"$PY" -u evaluate_orient.py --conditions tavplaus standard safe --seeds 0 1 2
echo "PLAUS FINAL DONE $(date)"
