#!/usr/bin/env bash
# Phase 6: causal leave-one-operation-out (L3 minus one op), then K1-K4 on them, then K7-K9 on all encoders.
cd "$(dirname "$0")"
PY=${PY:-python}
EP=100
while pgrep -f "run_phase5.sh" > /dev/null || pgrep -f "run_phase4.sh" > /dev/null; do sleep 60; done
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
ssl () { local m="$1" c="$2" s="$3"; local r="${m}_${c}_L3_sae_e${EP}_s${s}"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --condition "$c" --stem sae --seed "$s" --epochs "$EP" --name "$r"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
for s in 0 1 2; do ssl simclr standard-noflip $s; done
for c in standard-nojit standard-nocrop standard-noblur; do ssl simclr $c 0; done
LOO=""; for r in simclr_standard-noflip_L3_sae_e100_s{0,1,2} simclr_standard-{nojit,nocrop,noblur}_L3_sae_e100_s0 \
                 simclr_standard_L3_sae_e100_s{1,2} simclr_none_L3_sae_e100_s{1,2}; do
  [ -f "outputs/ssl/$r.pt" ] && LOO="$LOO $r"; done
step know_ssl_loo "$PY" -u -W ignore knowledge_audit.py --part ssl --tag _loo --runs $LOO
SAE=""; for m in simclr moco byol; do for c in none safe moderate standard cacl-L2-noknow cacl-L3-noknow; do SAE="$SAE ${m}_${c}_L3_sae_e100_s0"; done; done
PIX=""; for c in none safe moderate standard; do [ -f "outputs/ssl/simclr_${c}_L3_pixel_e100_s0.pt" ] && PIX="$PIX simclr_${c}_L3_pixel_e100_s0"; done
step extra_ssl "$PY" -u -W ignore knowledge_extra.py --part ssl --runs $SAE $PIX $LOO
step extra_sup "$PY" -u -W ignore knowledge_extra.py --part sup
echo "PHASE6 DONE $(date)"
