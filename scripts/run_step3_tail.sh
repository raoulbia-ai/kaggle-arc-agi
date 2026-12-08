#!/usr/bin/env bash
# Step 3 tail runner: works the sweep list BACKWARDS (wa30 -> sk48) in parallel
# with run_step3.sh, which works forwards. They meet in the middle.
#
# Coordination with run_step3.sh (never edit that script while it runs):
#   - run_step3.sh skips a game when its output JSON is non-empty, so this
#     runner writes a stub "claim" JSON before starting a game; poc_arms_obj
#     overwrites it wholesale on its first save() and never reads it.
#   - This runner skips a game when its JSON exists OR its log exists
#     (run_step3.sh creates the log via redirection the moment it starts a game).
#   - On failure with the stub still in place, the stub is removed so the
#     main loop can pick the game up.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
for G in wa30 tu93 tr87 sk48; do
  J="results/poc/objarms_${G}_s1_t232r3r_res_Qwen2.5-3B_it3.json"
  L="results/logs/objarms_${G}_s1_it3.log"
  [ -s "$J" ] && { echo "skip $G: json exists"; continue; }
  [ -e "$L" ] && { echo "skip $G: main loop started it"; continue; }
  echo '{"claim": "runner2"}' > "$J"
  echo "tail runner starting $G at $(date)"
  "$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game "$G" --seed 1 --test-seeds 2,3,2r,3r --dev-balance type --save-adapters --residual \
      --arms A,B,C --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it3 \
      > "$L" 2>&1
  rc=$?
  if [ $rc -ne 0 ] && grep -q '"claim": "runner2"' "$J" 2>/dev/null; then
    rm -f "$J"
    echo "tail runner: $G failed (rc=$rc) before first save; claim removed"
  fi
done
echo "tail runner done"
