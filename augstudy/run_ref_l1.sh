#!/usr/bin/env bash
# After the baseline queue: reference classifiers trained with L1 (plausible) augmentation + confidence audit.
cd "$(dirname "$0")"
PY="$HOME/.miniconda3/envs/llmenv/bin/python"
while pgrep -f "run_study.sh" > /dev/null; do sleep 60; done
"$PY" -u train_reference.py --aug L1 > outputs/logs/reference_L1.log 2>&1 && \
"$PY" -u evaluate_clinical.py --parts confidence --ref-tag _L1 > outputs/logs/clinical_conf_L1.log 2>&1
echo "REF L1 DONE $(date)" >> outputs/logs/reference_L1.log
