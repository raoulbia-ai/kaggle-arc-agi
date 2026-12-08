#!/usr/bin/env bash
# Iteration 2: lock-1 amendment; same 12 training runs; scored on seeking windows (2,3) AND random-play windows (2r,3r); adapters saved.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -q "^${PY}"; do sleep 30; done
for G in ar25 m0r0 sp80 re86; do
  "$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game "$G" --seed 1 --test-seeds 2,3,2r,3r --dev-balance residual --save-adapters --residual \
      --arms A,B,C --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it2 \
      > "results/logs/objarms_${G}_s1_it2.log" 2>&1
done
echo done
