#!/usr/bin/env bash
# Poll the visible-rerun kernel to completion and summarise its log (setsid-safe).
set -u
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
K="uvx --from kaggle kaggle"; TAG=${1:-kvis}
SC=/tmp/claude-1000/-home-raoulbia-projects-misc-kaggle-arc-agi/ad997d9f-57d1-492c-83b1-f7ef507cc79b/scratchpad/$TAG; mkdir -p $SC
sleep 120
for i in $(seq 1 90); do st=$($K kernels status raoulbiagioni/arc-action-economy-visible-rerun 2>&1 | tail -1); echo "$st" | grep -qiE "complete|error|cancel" && break; sleep 120; done
echo "VISIBLE: $st"
$K kernels output raoulbiagioni/arc-action-economy-visible-rerun -p $SC >/dev/null 2>&1
L=$SC/arc-action-economy-visible-rerun.log
grep -aoE "base model loaded[^\"]{0,80}|preload failed[^\"]{0,120}|model slot YES[^\"]{0,40}|barrier released[^\"]{0,80}|\[agent\] [a-z0-9-]+: (trained|lookahead|explore)[^\"]{0,140}|\[agent\] training skipped[^\"]{0,140}|VISIBLE RERUN DONE[^\"]{0,30}|total_levels_completed[^,]{0,12}" "$L" | sort | uniq -c | sort -rn | head -20
grep -aoE "\\\\\"score\\\\\": [0-9.]+" "$L" | head -1
grep -aoE "[a-z0-9]{4}-[0-9a-f]{8} - [A-Z0-9]+: count [0-9]+, levels completed [1-9]" "$L" | sed 's/ - .*levels completed / lvl /' | awk '{print $1, $3}' | sort -k1,1 -k2,2nr | awk '!s[$1]++' | tr '\n' ' '; echo
echo "VISIBLE POLL DONE"
