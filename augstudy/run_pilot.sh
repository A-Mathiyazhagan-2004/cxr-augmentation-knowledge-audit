#!/usr/bin/env bash
# CA-CL pilot: SimCLR seed 0 at L2 and L3, full model + 3 ablations. Runs after the baseline queue.
cd "$(dirname "$0")"
PY=${PY:-python}
EP=100
mkdir -p outputs/logs outputs/done
while pgrep -f "run_study.sh|run_ref_l1.sh" > /dev/null; do sleep 60; done
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
for lv in L3 L2; do
  for v in "full:know,correct,discount" "noknow:correct,discount" "nocorrect:know,discount" "nodiscount:know,correct"; do
    tag="${v%%:*}"; parts="${v#*:}"
    r="simclr_cacl-${lv}-${tag}_L3_sae_e${EP}_s0"
    step "ssl_$r" "$PY" -u pretrain_ssl.py --method simclr --condition "cacl-$lv" --cacl-parts "$parts" \
      --seed 0 --epochs "$EP" --name "$r"
    [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"
  done
done
echo "PILOT DONE $(date)"
