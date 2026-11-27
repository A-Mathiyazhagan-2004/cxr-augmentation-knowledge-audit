#!/usr/bin/env bash
# Final method (clinically-safe paper): transform-aware views (rotation +-20, crop 0.2-1, flip, gamma; no colour
# jitter, no blur) -> bank region mixing -> auxiliary head (rot, crop, gamma, flip, branch), lambda 0.5.
# Order: seed 0 for all 7 frameworks, SimCLR ablations, then seeds 1-2.
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
run () { local m="$1" tag="$2" s="$3"; shift 3; local r="${m}_${tag}_L3_sae_e20_s${s}"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --seed "$s" --epochs 20 --name "$r" "$@"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
M="simclr moco byol simsiam barlow vicreg dino"
for m in $M; do run $m tav 0 --condition tav; done
# ablations (SimCLR, seed 0); tavnoaux already exists
run simclr tavnobank 0 --condition tav --aux rot,crop,gamma,flip --exclude cosine,ssim,nmi,epi
run simclr tav-nobranch 0 --condition tav --aux rot,crop,gamma,flip
run simclr tav-noflip 0 --condition tav --aux rot,crop,gamma,branch
run simclr tav-norot 0 --condition tav --aux crop,gamma,flip,branch
for s in 1 2; do for m in $M; do run $m tav $s --condition tav; done; done
echo "TAV FINAL DONE $(date)"
