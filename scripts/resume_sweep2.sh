#!/usr/bin/env bash
# 2026-08-30 16:40: resume the step-3 lanes for the 17-game table (no agent evals in this chain).
# Two lanes at a time to leave ~50 GB for inference-engineering benchmarks; sk48 (arm C) and the
# bp35 rerun follow. Benchmarks may SIGSTOP the lanes briefly for clean timings.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
COMMON="--model Qwen/Qwen2.5-3B --seed 1 --test-seeds 2,3,2r,3r --dev-balance type --save-adapters --residual --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it3 --resume"
run() { "$PY" -u scripts/poc_arms_obj.py --game "$1" --arms "$2" $COMMON >> "results/logs/objarms_$1_s1_it3.log" 2>&1; echo "lane $1 done $(date)"; }
run tu93 A,B,C & P1=$!; sleep 60
run tr87 A,B,C & P2=$!
wait $P1; echo "tu93 finished $(date)"
run sk48 C & P3=$!
wait $P2; echo "tr87 finished $(date)"
mv results/poc/objarms_bp35_s1_t232r3r_res_Qwen2.5-3B_it3.json results/poc/partial_crash_objarms_bp35_it3.json 2>/dev/null
"$PY" -u scripts/poc_arms_obj.py --game bp35 --arms A,B,C --model Qwen/Qwen2.5-3B --seed 1 --test-seeds 2,3,2r,3r --dev-balance type --save-adapters --residual --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it3 > results/logs/objarms_bp35_s1_it3.log 2>&1
echo "BP35 RERUN DONE $(date)"
wait $P3; echo "sk48 finished $(date)"
echo "sweep2: done $(date)"
