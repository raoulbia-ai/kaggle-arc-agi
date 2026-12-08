#!/usr/bin/env bash
# Full ladder over the certified games, one rung at a time, expensive first.
# r4 runs first because it is already resident and is ~4x the cost of the rest.
set -uo pipefail
cd "$(dirname "$0")/.."
for rung in "${@:-r4 r3 r2 r1}"; do
  echo "########## $rung  $(date -Is) ##########"
  bash scripts/ladder_leg.sh "$rung" || echo "!! leg $rung failed, continuing"
done
echo "########## ALL LEGS DONE $(date -Is) ##########"
