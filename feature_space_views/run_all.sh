#!/usr/bin/env bash
# Resumable end-to-end driver. Each finished step writes outputs/done/<step>.
# Re-running skips finished steps.   Usage: bash run_all.sh [SSL_EPOCHS]
set -u
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
EPOCHS="${1:-50}"
mkdir -p outputs/done outputs/logs

step () {   # step <name> <command...>
  local name="$1"; shift
  if [ -f "outputs/done/$name" ]; then echo "[skip] $name"; return 0; fi
  echo "[$(date '+%F %T')] START $name"
  if "$@" > "outputs/logs/$name.log" 2>&1; then
    touch "outputs/done/$name"; echo "[$(date '+%F %T')] DONE  $name"
  else
    echo "[$(date '+%F %T')] FAIL  $name (see outputs/logs/$name.log)"; tail -5 "outputs/logs/$name.log"
  fi
}

ssl_eval () {  # ssl_eval <method> <condition> <seed>
  local run="${1}_${2}_L3_sae_s${3}"
  step "ssl_$run" "$PY" -u pretrain_ssl.py --method "$1" --condition "$2" --seed "$3" --epochs "$EPOCHS"
  [ -f "outputs/done/ssl_$run" ] && step "eval_$run" "$PY" -u evaluate.py --run "$run"
}

# 1. autoencoder banks (main)
step bank_base    "$PY" -u train_bank.py --tag base_only
step bank_v2      "$PY" -u train_bank.py --tag v2 --div-target 0.8
step bank_v1clean "$PY" -u train_bank.py --tag v1clean --lambda-k 0.01 --lambda-div 0 --lambda-rep 0

# 2. pilot: SimCLR seed 0, all conditions
for c in v2 v1clean safe standard none; do ssl_eval simclr $c 0; done
step analysis_pilot "$PY" -u analysis.py --banks v1clean v2 --ref v2

# 3. diversity-target sweep + component ablations (banks + SimCLR seed 0) -> F8
step bank_abl_tau0.6  "$PY" -u train_bank.py --tag abl_tau0.6 --div-target 0.6
step bank_abl_tau0.95 "$PY" -u train_bank.py --tag abl_tau0.95 --div-target 0.95
step bank_abl_tau0    "$PY" -u train_bank.py --tag abl_tau0 --div-target 0
step bank_abl_div0    "$PY" -u train_bank.py --tag abl_div0 --lambda-div 0
step bank_abl_rep0    "$PY" -u train_bank.py --tag abl_rep0 --lambda-rep 0
for c in abl_tau0.6 abl_tau0.95 abl_tau0 abl_div0 abl_rep0; do ssl_eval simclr $c 0; done
step ssl_simclr_v2_nomix "$PY" -u pretrain_ssl.py --method simclr --condition v2 --seed 0 --epochs "$EPOCHS" --mix-alpha 0 --name simclr_v2nomix_L3_sae_s0
[ -f outputs/done/ssl_simclr_v2_nomix ] && step eval_simclr_v2nomix "$PY" -u evaluate.py --run simclr_v2nomix_L3_sae_s0
step ssl_simclr_hybrid "$PY" -u pretrain_ssl.py --method simclr --condition v2+safe --seed 0 --epochs "$EPOCHS"
[ -f outputs/done/ssl_simclr_hybrid ] && step eval_simclr_hybrid "$PY" -u evaluate.py --run "simclr_v2+safe_L3_sae_s0"
step analysis_ablation "$PY" -u analysis.py --banks v1clean v2 --ref v2

# 4. main matrix: remaining frameworks seed 0, then seeds 1-2
for s in 0 1 2; do
  for m in simclr byol barlow moco dino; do
    for c in v2 v1clean safe standard none; do ssl_eval $m $c $s; done
  done
  step "analysis_after_seed$s" "$PY" -u analysis.py --banks v1clean v2 --ref v2
done
echo "ALL DONE $(date)"
