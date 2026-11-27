#!/usr/bin/env bash
# Phase 2: CA-CL without Know (Correct + Discount) on MoCo/BYOL (seed 0), then seeds 1-2 for SimCLR
# (all four plain levels + CA-CL-noKnow at L2 and L3). Runs after the pilot.
cd "$(dirname "$0")"
PY=${PY:-python}
EP=100
mkdir -p outputs/logs outputs/done
while pgrep -f "run_pilot.sh" > /dev/null; do sleep 60; done
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
cacl () { local m="$1" lv="$2" s="$3"; local r="${m}_cacl-${lv}-noknow_L3_sae_e${EP}_s${s}"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --condition "cacl-$lv" --cacl-parts correct,discount \
    --seed "$s" --epochs "$EP" --name "$r"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
plain () { local m="$1" c="$2" s="$3"; local r="${m}_${c}_L3_sae_e${EP}_s${s}"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --condition "$c" --seed "$s" --epochs "$EP" --name "$r"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
for m in moco byol; do for lv in L3 L2; do cacl "$m" "$lv" 0; done; done
for s in 1 2; do
  for lv in L3 L2; do cacl simclr "$lv" "$s"; done
  for c in none safe moderate standard; do plain simclr "$c" "$s"; done
done
echo "PHASE2 DONE $(date)"
