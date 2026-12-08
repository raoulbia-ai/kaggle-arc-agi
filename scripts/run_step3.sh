#!/usr/bin/env bash
# Step 3 breadth (endgame plan #2): it3 protocol on the 13 certified games not yet run.
# Waits for (a) all 39 recordings, (b) the GPU to be free of play_eval/poc_arms_obj.
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
GAMES="bp35 cd82 cn04 dc22 g50t ka59 ls20 s5i5 sc25 sk48 tr87 tu93 wa30"
need_files() { for G in $GAMES; do for S in 1 2 3; do
  [ -s "results/screen/probes_${G}_s${S}_n4000.json" ] || return 1; done; done; return 0; }
until need_files; do sleep 120; done
while ps -eo cmd --no-headers | grep -qE "^${PY} (-u )?scripts/(poc_arms_obj|play_eval)"; do sleep 60; done
for G in $GAMES; do
  [ -s "results/poc/objarms_${G}_s1_t232r3r_res_Qwen2.5-3B_it3.json" ] && continue
  "$PY" -u scripts/poc_arms_obj.py --model Qwen/Qwen2.5-3B --game "$G" --seed 1 --test-seeds 2,3,2r,3r --dev-balance type --save-adapters --residual \
      --arms A,B,C --repeats 3 --epochs 6 --eval-at 1,2,3,4,5,6 --lr-decay --n-shots 8,32 --tag it3 \
      > "results/logs/objarms_${G}_s1_it3.log" 2>&1
done
echo done
