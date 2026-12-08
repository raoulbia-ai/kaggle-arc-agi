#!/usr/bin/env bash
# Ladder over the certified games, tuned for wall-clock.
#
# Two changes vs ladder_night.sh:
#  1. REGIONS=0 for the expensive rungs. The bounding boxes are 3x the tokens
#     (19 s vs 5.8 s per decision at 8 candidates) and feed only the spatial
#     half of the dispersion score. r1 is cheap, so it KEEPS regions - if r1
#     never populates them, nothing was lost anywhere.
#  2. The three small rungs serve concurrently (14+18+30 = 62 GB) instead of one
#     after another. Decode is bandwidth-bound so this is not a clean 3x, but
#     image prefill on one model overlaps decode on another.
# The 27B still gets the box to itself: 70 GB leaves no room for company.
set -uo pipefail
cd "$(dirname "$0")/.."
GAMES=${GAMES:-"dc22 ka59 bp35 g50t cd82 sc25"}
STEPS=${STEPS:-120}; K=${K:-3}; SEED=${SEED:-1}
declare -A PORT=([r1]=8001 [r2]=8002 [r3]=8003 [r4]=8004)

wait_up() { # $1=rung
  for i in $(seq 1 90); do
    curl -sf "http://127.0.0.1:${PORT[$1]}/v1/models" >/dev/null 2>&1 && return 0
    pgrep -f "[v]llm serve" >/dev/null || { echo "!! $1: vllm died"; tail -20 /tmp/vllm-ladder/$1.log; return 1; }
    sleep 10
  done; return 1
}

run_rung() { # $1=rung  $2=REGIONS
  for g in $GAMES; do
    echo "-- $1 on $g (REGIONS=$2) $(date -Is) --"
    OPERATION_MODE=OFFLINE REGIONS=$2 uv run python scripts/run_probe_replay.py \
      "$g" "$STEPS" "$K" "$SEED" "$1" 2>&1 | grep -E "^$1 |base rate|no parseable"
  done
}

echo "########## PHASE 1: r4 alone  $(date -Is) ##########"
for o in r1 r2 r3 r5; do bash scripts/vllm_ladder.sh down $o >/dev/null 2>&1; done
bash scripts/vllm_ladder.sh up r4; wait_up r4 || exit 1
OPERATION_MODE=OFFLINE REGIONS=0 TRANSPORT=vllm VLLM_URL="http://127.0.0.1:8004/v1" \
  uv run python scripts/preflight.py r4 cd82 3 "$K" 2>&1 | grep -E "per-decision|32-step"
run_rung r4 0

echo "########## PHASE 2: r1+r2+r3 concurrently  $(date -Is) ##########"
bash scripts/vllm_ladder.sh down r4 >/dev/null 2>&1; sleep 10
bash scripts/vllm_ladder.sh up r1 r2 r3
for r in r1 r2 r3; do wait_up $r || echo "!! $r never came up"; done
free -g | sed -n 2p
run_rung r1 1 > /tmp/leg-r1.log 2>&1 &   # r1 keeps regions: the free check
run_rung r2 0 > /tmp/leg-r2.log 2>&1 &
run_rung r3 0 > /tmp/leg-r3.log 2>&1 &
wait
for r in r1 r2 r3; do echo "--- $r ---"; cat /tmp/leg-$r.log; done
echo "########## ALL LEGS DONE $(date -Is) ##########"
