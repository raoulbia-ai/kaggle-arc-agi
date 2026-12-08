#!/usr/bin/env bash
# Poll the visible-rerun kernel (v7 = agent iteration 2) to a terminal state, fetch the log.
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
K=raoulbiagioni/arc-action-economy-visible-rerun
for i in $(seq 1 180); do
  st=$(uvx --from kaggle kaggle kernels status $K 2>/dev/null | tail -1)
  case "$st" in *COMPLETE*|*ERROR*|*CANCEL*) echo "VISIBLE v7: $st at $(date)"; break;; esac
  sleep 60
done
mkdir -p results/kaggle/visible_v7
uvx --from kaggle kaggle kernels output $K -p results/kaggle/visible_v7 >/dev/null 2>&1
echo "VISIBLE v7 LOG FETCHED: $(ls results/kaggle/visible_v7 | tr '\n' ' ')"
