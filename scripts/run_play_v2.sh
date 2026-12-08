#!/usr/bin/env bash
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -qE "^(${PY} (-u )?scripts/(poc_arms_obj|play_eval|reselect_dev)|bash scripts/run_it3_rest.sh)"; do sleep 60; done
OPERATION_MODE=OFFLINE "$PY" -u scripts/play_eval.py --agent play --games all --max-actions 1000 --budget-s 295 --tag play_v2 > results/logs/play_v2.log 2>&1
echo done
