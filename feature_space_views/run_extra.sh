#!/usr/bin/env bash
# Extra-findings probes (14 findings + 14-label multi-label) on frozen models. Low priority, 6 threads.
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
# 1) seed-0 models that already exist: proposed and safe, all seven frameworks
nice -n 19 "$PY" -u evaluate_extra.py --conditions "v3+safe" safe --seeds 0
# 2) after the training queue: seeds 1-2 and the standard baseline
while pgrep -f "bash run_final.sh" >/dev/null; do sleep 120; done
nice -n 19 "$PY" -u evaluate_extra.py --conditions "v3+safe" safe --seeds 1 2
nice -n 19 "$PY" -u evaluate_extra.py --conditions standard --seeds 0
nice -n 19 "$PY" -u evaluate_extra.py --runs simclr_v3_L3_sae_e20_s0 "simclr_v3+safe-v5bank_L3_sae_e20_s0"
echo "EXTRA DONE $(date)"
