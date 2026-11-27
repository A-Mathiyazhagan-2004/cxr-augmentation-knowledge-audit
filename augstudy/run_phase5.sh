#!/usr/bin/env bash
# Phase 5: knowledge audit. Supervised pairs (K6), then probes K1-K4 on SSL encoders and supervised models.
cd "$(dirname "$0")"
PY=${PY:-python}
while pgrep -f "run_phase4.sh" > /dev/null; do sleep 60; done
step () { local name="$1"; shift
  [ -f "outputs/done/$name" ] && { echo "[skip] $name"; return 0; }
  echo "[$(date "+%F %T")] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then touch "outputs/done/$name"; echo "[$(date "+%F %T")] DONE  $name"
  else echo "[$(date "+%F %T")] FAIL  $name"; tail -3 "outputs/logs/$name.log"; fi; }
T="iu_cardiomegaly sz_tb"
step ref_s1 "$PY" -u train_reference.py --tasks $T --seed 1
step ref_L2 "$PY" -u train_reference.py --tasks $T --aug L2
step ref_L3 "$PY" -u train_reference.py --tasks $T --aug L3
step know_weights "$PY" -u -W ignore knowledge_audit.py --part weights
step know_sup "$PY" -u -W ignore knowledge_audit.py --part sup
PIX=""; for c in none safe moderate standard; do [ -f "outputs/ssl/simclr_${c}_L3_pixel_e100_s0.pt" ] && PIX="$PIX simclr_${c}_L3_pixel_e100_s0"; done
SAE=""; for m in simclr moco byol; do for c in none safe moderate standard cacl-L2-noknow cacl-L3-noknow; do SAE="$SAE ${m}_${c}_L3_sae_e100_s0"; done; done
step know_ssl "$PY" -u -W ignore knowledge_audit.py --part ssl --runs $SAE $PIX
echo "PHASE5 DONE $(date)"
