#!/usr/bin/env bash
# bp35's it3 run was truncated by the 2026-08-24 DGX crash (JSON written incrementally, so
# run_step3.sh's exists-check skipped it). Re-run it right after the sweep exits, before play_v3.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while kill -0 62461 2>/dev/null; do sleep 1; done          # run_step3.sh PID
mv results/poc/objarms_bp35_s1_t232r3r_res_Qwen2.5-3B_it3.json results/poc/partial_crash_objarms_bp35_it3.json 2>/dev/null
"$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game bp35 --seed 1 --test-seeds 2,3,2r,3r --dev-balance type --save-adapters --residual \
    --arms A,B,C --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it3 \
    > results/logs/objarms_bp35_s1_it3.log 2>&1
echo "BP35 RERUN DONE"
