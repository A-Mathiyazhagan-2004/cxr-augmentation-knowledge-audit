#!/usr/bin/env bash
# Phase 8: seeds 1 and 2 for the single-seed leave-one-operation-out conditions, then the knowledge audit on them.
cd "$(dirname "$0")"
PY=${PY:-python}
EP=100
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
ssl () { local m="$1" c="$2" s="$3"; local r="${m}_${c}_L3_sae_e${EP}_s${s}"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --condition "$c" --stem sae --seed "$s" --epochs "$EP" --name "$r"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
for s in 1 2; do for c in standard-nojit standard-nocrop standard-noblur; do ssl simclr $c $s; done; done
LOO=""; for r in simclr_standard-{nojit,nocrop,noblur}_L3_sae_e100_s{1,2}; do
  [ -f "outputs/ssl/$r.pt" ] && LOO="$LOO $r"; done
step know_ssl_loo2 "$PY" -u -W ignore knowledge_audit.py --part ssl --tag _loo2 --runs $LOO
step extra_ssl_loo2 "$PY" -u -W ignore knowledge_extra.py --part ssl --tag _loo2 --runs $LOO
echo "PHASE8 DONE $(date)"
