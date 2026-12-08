#!/usr/bin/env bash
# Waits for the running 10-epoch sweep to finish, then runs the controlled
# diagnostic that isolates ONE variable: whether scoring mid-training is what
# broke the result.
#
#   sweep      seed 1, scores at epochs 1/3/6/10 -> epoch 3 scored 0.0004
#   diagnostic seed 1, scores at epoch 3 ONLY    -> matches the old script's shape
#   old run    no seed, scored at epoch 3 only   -> 0.1302
#
# If the diagnostic lands near 0.13, pausing to score is corrupting training and
# the bug is ours. If it lands near 0.000, the epoch-1 scoring is innocent and
# the original 0.1302 was simply fragile to the random start.
set -u

PY=/home/raoulbia/.python-vllm-custom/bin/python
REPO=/home/raoulbia/projects-misc/kaggle-arc-agi
WATCH_PID=${1:-1135182}
LOG=$REPO/results/logs/g3diag_re86_s1.log

cd "$REPO" || exit 1

# wait for the sweep to release the GPU
while kill -0 "$WATCH_PID" 2>/dev/null; do sleep 30; done

echo "=== sweep (pid $WATCH_PID) finished; starting diagnostic ===" > "$LOG"
"$PY" -u scripts/poc_epochs.py re86 Qwen/Qwen3.5-2B 3 1 3 endonly >> "$LOG" 2>&1
echo "=== diagnostic exited $? ===" >> "$LOG"
