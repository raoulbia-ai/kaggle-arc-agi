#!/usr/bin/env bash
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -qE "^(${PY}|bash scripts/run_g2s2.sh|bash scripts/run_g2s_toy4.sh)"; do sleep 30; done
"$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game re86 --seed 1 --arms A,B,C --repeats 3 \
   --epochs 6 --eval-at 1,2,3,4,5,6 --conn8 --lr-decay --dev 40 --tag c8decaydev > results/logs/objarms_re86_s1_c8decaydev.log 2>&1
echo done
