#!/usr/bin/env bash
# Augmentation study, approved part: reference classifiers + clinical audit, then the plain levels
# (L0 none, L1 safe, L2 moderate, L3 standard) and the L0 technique (v3 = bank feature views),
# 7 frameworks x 3 seeds. The L1-L3 techniques are NOT run here (pending approval).
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
EP="${EP:-100}"
mkdir -p outputs/logs outputs/done
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
while pgrep -f "train_bank.py" > /dev/null; do sleep 60; done     # bank must be finished
step reference "$PY" -u train_reference.py
[ -f outputs/done/reference ] && step clinical_conf "$PY" -u evaluate_clinical.py --parts confidence fd
run () { local m="$1" c="$2" s="$3"; local r="${m}_${c}_L3_sae_e${EP}_s${s}"
  step "ssl_$r" "$PY" -u pretrain_ssl.py --method "$m" --condition "$c" --seed "$s" --epochs "$EP" --name "$r"
  [ -f "outputs/done/ssl_$r" ] && step "eval_$r" "$PY" -u evaluate.py --run "$r"; }
M="${M:-simclr moco byol}"   # immediate: 3 frameworks; later: simsiam barlow vicreg dino
for s in ${SEEDS:-0}; do   # immediate: seed 0; later: SEEDS="1 2"
  for c in none safe moderate standard v3; do
    for m in $M; do run "$m" "$c" "$s"; done
  done
done
echo "STUDY BASELINES DONE $(date)"
