#!/usr/bin/env bash
# Diagnostic A (no training): heuristic + in-context, same K and shot sets, scored on the memo's random-play playthrough-2 windows.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -q "^${PY}"; do sleep 30; done
for G in ar25 m0r0 sp80 re86; do
  "$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game "$G" --seed 1 --test-seeds 2 --test-n 400 --residual \
      --arms A,B --repeats 3 --n-shots 8,32 --tag diagA > "results/logs/objarms_${G}_s1_diagA.log" 2>&1
done
echo done
