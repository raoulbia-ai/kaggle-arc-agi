#!/usr/bin/env bash
# Apply the it3 selection rule (dev carved by correction type) to the other three games -- one rule for all.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -qE "^${PY} (-u )?scripts/(poc_arms_obj|play_eval)"; do sleep 60; done
for G in ar25 sp80 re86; do
  "$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game "$G" --seed 1 --test-seeds 2,3,2r,3r --dev-balance type --save-adapters --residual \
      --arms A,B,C --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it3 \
      > "results/logs/objarms_${G}_s1_it3.log" 2>&1
done
echo done
