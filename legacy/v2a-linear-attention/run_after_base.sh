#!/usr/bin/env bash
# Runs once the "before" base-model run releases the GPU:
#   1. settle the anchor question (is the loss change a redefinition or a bug?)
#   2. re-run both models with the corrected LoRA targets
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1

while pgrep -f "[p]oc_arms.py" >/dev/null; do sleep 30; done

"$PY" -u scripts/verify_anchor.py Qwen/Qwen3.5-2B 64 > results/logs/verify_anchor.log 2>&1

for M in Qwen/Qwen3.5-2B empero-ai/Qwen3.8-2B-Distill; do
  SHORT=$(basename "$M")
  "$PY" -u scripts/poc_arms.py --model "$M" --game re86 --seed 1 \
      --arms A,B,C --repeats 3 --epochs 10 --eval-at 3,6,10 \
      --batch 1 --gen-batch 8 --tag fixedlora \
      > "results/logs/arms_re86_s1_${SHORT}_fixedlora.log" 2>&1
done
echo "chain complete"
