#!/usr/bin/env bash
# 2026-08-29 resume after the user-requested GPU halt. Three lanes, staggered starts.
# sk48: arm C only (user decision: its remaining K=32 in-context windows are ~1-2 GPU-days for a
# verdict already known to be ~0.00; the paper footnotes 2 of 3 K=32 repeats for sk48).
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
COMMON="--model Qwen/Qwen2.5-3B --seed 1 --test-seeds 2,3,2r,3r --dev-balance type --save-adapters --residual --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it3 --resume"
setsid nohup "$PY" -u scripts/poc_arms_obj.py --game tu93 --arms A,B,C $COMMON >> results/logs/objarms_tu93_s1_it3.log 2>&1 < /dev/null &
echo "tu93 resumed pid $! at $(date)"; sleep 60
setsid nohup "$PY" -u scripts/poc_arms_obj.py --game tr87 --arms A,B,C $COMMON >> results/logs/objarms_tr87_s1_it3.log 2>&1 < /dev/null &
echo "tr87 resumed pid $! at $(date)"; sleep 60
setsid nohup "$PY" -u scripts/poc_arms_obj.py --game sk48 --arms C $COMMON >> results/logs/objarms_sk48_s1_it3.log 2>&1 < /dev/null &
echo "sk48 (arm C only) resumed pid $! at $(date)"; sleep 30
setsid nohup bash scripts/run_agent_chain.sh > results/logs/agent_chain.launch.log 2>&1 < /dev/null &
echo "agent chain pid $! at $(date)"
