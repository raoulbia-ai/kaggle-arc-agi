#!/usr/bin/env bash
# Full local play evaluation of the v1 agent on all 25 public games, 295 s/game, after the GPU is free.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -qE "^${PY} (-u )?scripts/(poc_arms_obj|play_eval)"; do sleep 30; done
OPERATION_MODE=OFFLINE "$PY" -u scripts/play_eval.py --agent play --games all --max-actions 1000 --budget-s 295 --tag play_v1 > results/logs/play_v1.log 2>&1
echo done
