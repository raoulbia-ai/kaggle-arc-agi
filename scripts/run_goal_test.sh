#!/usr/bin/env bash
# Goal-guess quick test (2026-08-30): heuristic-only play, 6 games where any agent ever finished
# a level. goal0 = current objective (change/novelty), goal1 = LM-guessed target seeking.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
G=ar25,lf52,lp85,r11l,tn36,vc33
ARC_NO_MODEL=1 ARC_GOAL=1 OPERATION_MODE=OFFLINE "$PY" -u scripts/play_eval.py --agent play --games $G --max-actions 1000 --budget-s 295 --tag goal1 > results/logs/goal1.log 2>&1
echo "goal1 done $(date)"
ARC_NO_MODEL=1 ARC_GOAL=0 OPERATION_MODE=OFFLINE "$PY" -u scripts/play_eval.py --agent play --games $G --max-actions 1000 --budget-s 295 --tag goal0 > results/logs/goal0.log 2>&1
echo "goal0 done $(date)"
