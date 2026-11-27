#!/usr/bin/env bash
# Pilot round 2, seed 0, SimCLR. Views matched to the standard recipe (crop 0.2-1, flip, brightness/contrast jitter,
# blur; no rotation), each view's parameters predicted by the auxiliary head.
#   tavstd        : std views -> bank region mixing -> + head (crop, photometric, flip, branch)
#   tavstdnobank  : std views -> base encoder only    -> + head (crop, photometric, flip)
# Rule fixed in advance: the method is final if tavstd beats standard (test 0.865 / val 0.891) on BOTH.
# If only tavstdnobank beats standard, the head is the contribution and the bank becomes an ablation.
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
run simclr tavstd --condition tav --tav-views std --aux crop,gamma,flip,branch
run simclr tavstdnobank --condition tav --tav-views std --aux crop,gamma,flip --exclude cosine,ssim,nmi,epi
echo "PILOT DONE $(date)"
