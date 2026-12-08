#!/usr/bin/env bash
# Poll one submission id to resolution (setsid-safe). Usage: poll_submission.sh <id>
set -u; ID=${1:?id}
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
for i in $(seq 1 48); do
  st=$(uvx --from kaggle kaggle competitions submissions -c arc-prize-2026-arc-agi-3 2>/dev/null | grep -a "^$ID")
  echo "[$i] $(date -u +%H:%M) $st"
  echo "$st" | grep -q "PENDING" || break
  sleep 900
done
echo "SUBMISSION $ID RESOLVED"
