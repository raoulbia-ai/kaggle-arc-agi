#!/usr/bin/env bash
# G2s chain: after the running toy_walls job, run the other two toy games, then
# re86 (G3 attempt). Waits on the interpreter path, not a script name.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -q "^${PY}"; do sleep 15; done
for G in toy_walls toy_push toy_switch re86; do
  "$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game "$G" --seed 1 \
      --arms A,B,C --repeats 3 --epochs 6 --eval-at 2,4,6 --tag g2s \
      > "results/logs/objarms_${G}_s1.log" 2>&1
done
echo done
