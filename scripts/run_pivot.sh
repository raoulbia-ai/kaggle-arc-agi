#!/usr/bin/env bash
# The pivot run: full-attention model, three arms, three repeats.
#   1. wait for the model gate to release the GPU
#   2. R5.7 cost check FIRST -- our own rule: no long run without one
#   3. three arms x three repeats on Qwen2.5-3B
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
M=Qwen/Qwen2.5-3B
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1

# Wait on the INTERPRETER, anchored to the start of the command line -- not on a
# script name appearing anywhere in it. A name pattern also matches the harness
# wrapper shells that launched the job and outlive it, so this loop once waited
# 37 minutes for a process that had already exited. Third time this project has
# been bitten by matching a name instead of the thing itself.
while ps -eo cmd --no-headers | grep -q "^${PY}"; do sleep 20; done

"$PY" -u scripts/preflight_train.py "$M" re86 1,2,4 > results/logs/preflight_Qwen2.5-3B.log 2>&1

"$PY" -u scripts/poc_arms.py --model "$M" --game re86 --seed 1 \
    --arms A,B,C --repeats 3 --epochs 10 --eval-at 3,6,10 \
    --batch 1 --gen-batch 8 --tag pivot \
    > results/logs/arms_re86_s1_Qwen2.5-3B_pivot.log 2>&1
echo done
