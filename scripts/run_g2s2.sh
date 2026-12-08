#!/usr/bin/env bash
# G2s on toy2 games, original recipe and improved recipe, then re86 (G3) both ways.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -q "^${PY}"; do sleep 15; done
run() { "$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game "$1" --seed 1 \
          --arms A,B,C --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --tag "$2" ${3:-} \
          > "results/logs/objarms_$1_s1_$2.log" 2>&1; }
for G in toy2_walls toy2_push toy2_switch; do
  run "$G" base
  run "$G" decaydev "--lr-decay --dev 40"
done
run re86 base
run re86 decaydev "--lr-decay --dev 40"
echo done
