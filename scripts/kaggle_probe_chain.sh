#!/usr/bin/env bash
# Poll probe -> push visible rerun on T4 -> poll -> pull logs. Runs under setsid so a session
# restart cannot kill it; writes results/logs/kaggle_chain.log with sentinel lines.
set -u
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
K="uvx --from kaggle kaggle"
SC=/tmp/claude-1000/-home-raoulbia-projects-misc-kaggle-arc-agi/ad997d9f-57d1-492c-83b1-f7ef507cc79b/scratchpad
for i in $(seq 1 60); do st=$($K kernels status raoulbiagioni/arc-action-economy-gpu-probe 2>&1 | tail -1); echo "$st" | grep -qiE "complete|error|cancel" && break; sleep 60; done
echo "PROBE: $st"
mkdir -p $SC/kprobe6; $K kernels output raoulbiagioni/arc-action-economy-gpu-probe -p $SC/kprobe6 >/dev/null 2>&1
grep -aoE "GPU[^\"]{0,80}|\[agent\] [a-z0-9]+: [^\"]{0,160}|\[agent\] gradient[^\"]{0,60}|\[agent\] base model loaded[^\"]{0,80}|\[agent\] training skipped[^\"]{0,120}|PROBE [^\"]{0,200}" $SC/kprobe6/*.log | sort | uniq -c | sort -rn | head -16
echo "--- pushing visible rerun (T4) ---"
for i in $(seq 1 20); do out=$($K kernels push -p submission/visible_rerun --accelerator NvidiaTeslaT4 2>&1 | tail -1); echo "$out"; echo "$out" | grep -q successfully && break; sleep 120; done
for i in $(seq 1 90); do st=$($K kernels status raoulbiagioni/arc-action-economy-visible-rerun 2>&1 | tail -1); echo "$st" | grep -qiE "complete|error|cancel" && break; sleep 120; done
echo "VISIBLE: $st"
mkdir -p $SC/kvis6; $K kernels output raoulbiagioni/arc-action-economy-visible-rerun -p $SC/kvis6 >/dev/null 2>&1
L=$(ls $SC/kvis6/arc-action-economy-visible-rerun.log)
grep -aoE "base model loaded[^\"]{0,80}|preload failed[^\"]{0,120}|model slot YES[^\"]{0,40}|\[agent\] [a-z0-9-]+: (trained|lookahead)[^\"]{0,140}|\[agent\] gradient[^\"]{0,60}|\[agent\] training skipped[^\"]{0,140}|VISIBLE RERUN DONE[^\"]{0,30}|total_levels_completed[^,]{0,12}" "$L" | sort | uniq -c | sort -rn | head -16
grep -aoE "\\\\\"score\\\\\": [0-9.]+" "$L" | head -1
grep -aoE "[a-z0-9]{4}-[0-9a-f]{8} - [A-Z0-9]+: count [0-9]+, levels completed [1-9]" "$L" | sed 's/ - .*levels completed / lvl /' | awk '{print $1, $3}' | sort -k1,1 -k2,2nr | awk '!s[$1]++' | tr '\n' ' '; echo
echo "KAGGLE CHAIN DONE"
