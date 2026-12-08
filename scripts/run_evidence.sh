#!/usr/bin/env bash
# Evidence sprint, seed-1 runs + cross-playthrough, on the screened shortlist.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -q "^${PY}"; do sleep 30; done
COMMON="--model Qwen/Qwen2.5-3B --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --dev 40 --n-shots 8,32"
for G in ar25 m0r0 sp80 re86; do
  "$PY" -u scripts/poc_arms_obj.py --game "$G" --seed 1 --arms A,B,C $COMMON --tag ev \
      > "results/logs/objarms_${G}_s1_ev.log" 2>&1
  "$PY" -u scripts/poc_arms_obj.py --game "$G" --seed 1 --test-seed 2 --arms A,B,C $COMMON --tag evx \
      > "results/logs/objarms_${G}_s1_t2_evx.log" 2>&1
done
echo done
