#!/usr/bin/env bash
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -qE "^(${PY} (-u )?scripts/(poc_arms_obj|play_eval|reselect_dev|smoke_submission)|bash scripts/run_step3.sh)"; do sleep 60; done
OPERATION_MODE=OFFLINE "$PY" -u scripts/play_eval.py --agent play --games all --max-actions 1000 --budget-s 295 --tag play_v3 > results/logs/play_v3.log 2>&1
echo done
