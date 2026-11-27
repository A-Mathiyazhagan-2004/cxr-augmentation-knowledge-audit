#!/usr/bin/env bash
# Runs after run_final.sh: SimCLR ablation (ii) safe + global mixing (no feature crop), loss-specific bank.
cd "$(dirname "$0")"
while pgrep -f "bash run_final.sh" >/dev/null; do sleep 60; done
PY="$HOME/.miniconda3/envs/llmenv/bin/python"; r=simclr_v2+safe_L3_sae_e20_s0
[ -f outputs/done/ssl_$r ] || { "$PY" -u pretrain_ssl.py --method simclr --seed 0 --epochs 20 --name $r --condition v2+safe > outputs/logs/ssl_$r.log 2>&1 && touch outputs/done/ssl_$r; }
[ -f outputs/done/eval_$r ] || { "$PY" -u evaluate.py --run $r > outputs/logs/eval_$r.log 2>&1 && touch outputs/done/eval_$r; }
echo "AFTER DONE $(date)"
