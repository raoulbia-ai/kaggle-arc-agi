#!/usr/bin/env bash
# Approved retry of the v1 smoke submission (user, 2026-08-24). Submits the LATEST
# kernel version after the daily quota resets at midnight UTC.
set -u
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
now=$(date -u +%s); target=$(date -u -d "tomorrow 00:15" +%s)
sleep $(( target - now ))
uvx --from kaggle kaggle competitions submit arc-prize-2026-arc-agi-3 \
  -k raoulbiagioni/arc-action-economy-v1 -v "${KVER:?set KVER}" -f submission.parquet \
  -m "v1 smoke retry (approved): playing agent; prior rerun scored 0.00 in ~45min" 2>&1
sleep 120
for i in $(seq 1 40); do
  st=$(uvx --from kaggle kaggle competitions submissions -c arc-prize-2026-arc-agi-3 2>/dev/null | sed -n 3p)
  echo "[$i] $st"
  echo "$st" | grep -q "PENDING" || break
  sleep 900
done
echo "RETRY RESOLVED"
