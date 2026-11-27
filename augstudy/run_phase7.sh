#!/usr/bin/env bash
# Phase 7: independent expert-model checks (TorchXRayVision) on 350 test films x 14 conditions.
cd "$(dirname "$0")"
while pgrep -f "run_phase6.sh" > /dev/null; do sleep 60; done
echo "[$(date "+%F %T")] START expert_checks"
if ${PY:-python} -u -W ignore expert_checks.py --n-per-ds 100 > outputs/logs/expert_checks.log 2>&1; then
  touch outputs/done/expert_checks; echo "[$(date "+%F %T")] DONE  expert_checks"; else echo "FAIL expert_checks"; tail -3 outputs/logs/expert_checks.log; fi
echo "PHASE7 DONE $(date)"
