#!/usr/bin/env bash
# Submission-path chain v3 (2026-08-30 00:20). tu93 + tr87 lanes stay PAUSED (SIGSTOP, ~60 GB
# held, 53 GB free) during the agent evals; sk48's lane was dropped to free memory (its arm-C
# repeat 0 is redone via --resume afterwards). Then lanes resume, sk48 relaunches, bp35 last.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
LANES="701772 702077"               # tu93 tr87 (poc_arms_obj, paused)
alive() { for p in $LANES; do kill -0 $p 2>/dev/null && echo $p; done; }
kill -STOP $(alive) 2>/dev/null; sleep 2
echo "chain: lanes paused ($(alive | tr '\n' ' ')) at $(date)"
ARC_AGENT_ITER=1 OPERATION_MODE=OFFLINE "$PY" -u scripts/play_eval.py --agent play --games all --max-actions 1000 --budget-s 295 --tag play_v3 > results/logs/play_v3.log 2>&1
echo "chain: play_v3 done at $(date)"
ARC_AGENT_ITER=2 OPERATION_MODE=OFFLINE "$PY" -u scripts/play_eval.py --agent play --games all --max-actions 1000 --budget-s 295 --tag play_v4 > results/logs/play_v4.log 2>&1
echo "chain: play_v4 done at $(date)"
kill -CONT $(alive) 2>/dev/null
echo "chain: lanes resumed at $(date)"
COMMON="--model Qwen/Qwen2.5-3B --seed 1 --test-seeds 2,3,2r,3r --dev-balance type --save-adapters --residual --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it3 --resume"
"$PY" -u scripts/poc_arms_obj.py --game sk48 --arms C $COMMON >> results/logs/objarms_sk48_s1_it3.log 2>&1 &
SK=$!; echo "chain: sk48 (arm C, resume) relaunched pid $SK at $(date)"
while [ -n "$(alive)" ] || kill -0 $SK 2>/dev/null; do sleep 60; done
while ps -eo cmd --no-headers | grep -qE "^${PY} (-u )?scripts/(poc_arms_obj|play_eval)"; do sleep 30; done
echo "chain: sweep done at $(date)"
mv results/poc/objarms_bp35_s1_t232r3r_res_Qwen2.5-3B_it3.json results/poc/partial_crash_objarms_bp35_it3.json 2>/dev/null
"$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game bp35 --seed 1 --test-seeds 2,3,2r,3r --dev-balance type --save-adapters --residual \
    --arms A,B,C --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it3 \
    > results/logs/objarms_bp35_s1_it3.log 2>&1
echo "BP35 RERUN DONE at $(date)"
echo "chain: done"
