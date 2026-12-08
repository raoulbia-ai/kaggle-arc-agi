#!/usr/bin/env bash
# Integration check of the engineered lookahead (newline stop, merged LoRA, play grammar):
# 6 games, model on (ITER=2), lanes paused for clean timing.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
L=$(ps -eo pid,args | awk '$2 ~ /python$/ && $4=="scripts/poc_arms_obj.py" {print $1}' | tr '\n' ' ')
[ -n "$L" ] && kill -STOP $L && echo "paused lanes: $L"
ARC_AGENT_ITER=2 ARC_GOAL=0 OPERATION_MODE=OFFLINE "$PY" -u scripts/play_eval.py --agent play --games ar25,lf52,lp85,r11l,tn36,vc33 --max-actions 1000 --budget-s 295 --tag play_v5_small > results/logs/play_v5_small.log 2>&1
[ -n "$L" ] && kill -CONT $L && echo "resumed lanes"
echo "play_v5_small done $(date)"
