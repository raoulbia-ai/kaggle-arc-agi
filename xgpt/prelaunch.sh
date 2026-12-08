#!/bin/bash
# detached: wait for base download -> real-model dry run -> freeze prereg -> journal -> launch pipeline
set -u
XG=/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt; CODE=/home/raoulbia/projects-misc/kaggle-arc-agi/xgpt
FP8=/home/raoulbia/.cache/huggingface/hub/models--vrfai--Qwen3.6-27B-FP8/snapshots/70462b01826175b3f45fa80065184167ddc973fb
PY=/home/raoulbia/.python-vllm-custom/bin/python
export PATH=/home/raoulbia/.local/bin:$PATH
echo "$(date -Is) prelaunch: waiting for base download"
until grep -q "BASE-DOWNLOAD-DONE" $XG/download_base.log; do sleep 30; done
if ! grep -q "BASE-DOWNLOAD-DONE exit=0" $XG/download_base.log; then
  echo "$(date -Is) download reported failure; retrying once"; bash $XG/download_base.sh >> $XG/download_base.log 2>&1
fi
B=$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen3.6-27B/snapshots/* | tail -1)
n=$(ls $B/*.safetensors 2>/dev/null | wc -l)
[ "$n" = 15 ] || { echo "PRELAUNCH-FAIL shards=$n"; exit 1; }
cd $CODE
echo "$(date -Is) dry run (real model, 6 examples, fold A)"
XGPT_BASE=$B XGPT_TOKENIZER=$FP8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $PY train_lora.py --train-fold A --out $XG/dry --max-len 8192 --dry-steps 6 || { echo "PRELAUNCH-FAIL dry run"; exit 1; }
python3 freeze.py $XG/dry/train_log.jsonl || { echo "PRELAUNCH-FAIL freeze"; exit 1; }
python3 journal_prereg.py || { echo "PRELAUNCH-FAIL journal"; exit 1; }
setsid nohup /usr/bin/python3 pipeline.py >> $XG/pipeline.stdout 2>&1 < /dev/null &
echo "PRELAUNCH-DONE pipeline pid $! $(date -Is)"
