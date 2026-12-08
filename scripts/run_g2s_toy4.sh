#!/usr/bin/env bash
# After the running chain: toy4 games, both recipes.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -qE "^(${PY}|bash scripts/run_g2s2.sh)"; do sleep 30; done
run() { "$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game "$1" --seed 1 \
          --arms A,B,C --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --tag "$2" ${3:-} \
          > "results/logs/objarms_$1_s1_$2.log" 2>&1; }
for G in toy4_walls toy4_push toy4_switch; do
  run "$G" decaydev "--lr-decay --dev 40"
  run "$G" base
done
echo done
