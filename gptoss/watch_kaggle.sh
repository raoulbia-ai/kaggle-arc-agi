#!/bin/bash
# Emit one line per status change for the Stage A kernel and the faithful-Duck floor submission.
# Exits once the kernel is terminal AND the submission has a final status.
K=raoulbiagioni/taaf-duck-step2-gptoss; SUB=56188449
cd /home/raoulbia/projects-misc/kaggle-arc-agi
prev_k=""; prev_s=""
while true; do
  k=$(timeout 120 uvx --from kaggle kaggle kernels status $K 2>&1 | grep -oE 'KernelWorkerStatus\.[A-Z_]+|40[0-9][^\n]{0,60}' | head -1 || true)
  s=$(timeout 120 uvx --from kaggle kaggle competitions submissions -c arc-prize-2026-arc-agi-3 2>&1 | grep -E "^$SUB " | grep -oE 'SubmissionStatus\.[A-Z]+ +[0-9.]*' | head -1 || true)
  ts=$(date +%H:%M)
  [ -n "$k" ] && [ "$k" != "$prev_k" ] && { echo "$ts STAGE-A kernel $K: $k"; prev_k="$k"; }
  [ -n "$s" ] && [ "$s" != "$prev_s" ] && { echo "$ts DUCK-FLOOR submission $SUB: $s"; prev_s="$s"; }
  case "$k" in *COMPLETE*|*ERROR*|*CANCEL*) kt=1;; *) kt=0;; esac
  case "$s" in *COMPLETE*|*ERROR*) st=1;; *) st=0;; esac
  [ $kt = 1 ] && [ $st = 1 ] && { echo "$ts WATCH DONE"; exit 0; }
  sleep 180
done
