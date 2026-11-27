#!/usr/bin/env bash
# Phase 4 (reviewer-proofing): pixel-backbone check (SimCLR, L0-L3, seed 0), SimCLR seeds 1-2 for the L0
# techniques, then MoCo/BYOL seeds 1-2 for the four levels and CA-CL.
cd "$(dirname "$0")"
PY=${PY:-python}
EP=100
mkdir -p outputs/logs outputs/done
if [ "$1" = "smoke" ]; then
  for c in none standard; do $PY -u pretrain_ssl.py --method simclr --condition $c --stem pixel --epochs 1 --max-steps 3 --name smoke_px 2>&1 | tail -1; done
  exit 0
fi
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
ssl () { local m="$1" c="$2" s="$3" stem="$4" extra="$5"; local tag="${c}"
  local cond="$c"; local parts=""
  case "$c" in cacl-L2-noknow) cond=cacl-L2; parts="--cacl-parts correct,discount";;
               cacl-L3-noknow) cond=cacl-L3; parts="--cacl-parts correct,discount";; esac
  local r="${m}_${tag}_L3_${stem}_e${EP}_s${s}"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --condition "$cond" $parts --stem "$stem" --seed "$s" --epochs "$EP" --name "$r"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
for c in none safe moderate standard; do ssl simclr "$c" 0 pixel; done
for s in 1 2; do for c in v3 fa-devries fa-mochi; do ssl simclr "$c" "$s" sae; done; done
for s in 1 2; do for m in moco byol; do
  for c in none safe moderate standard cacl-L2-noknow cacl-L3-noknow; do ssl "$m" "$c" "$s" sae; done
done; done
echo "PHASE4 DONE $(date)"
