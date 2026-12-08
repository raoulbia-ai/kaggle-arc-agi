#!/usr/bin/env bash
set -u
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while kill -0 1206459 2>/dev/null; do sleep 60; done   # play_v2's PID: don't distort its timing
OPERATION_MODE=OFFLINE /home/raoulbia/.python-vllm-custom/bin/python -u scripts/smoke_submission.py re86 150 \
  > results/logs/smoke_submission.log 2>&1
tail -2 results/logs/smoke_submission.log
