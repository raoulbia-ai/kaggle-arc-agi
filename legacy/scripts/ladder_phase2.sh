#!/usr/bin/env bash
# Small rungs: start SEQUENTIALLY, then serve concurrently.
#
# Starting them together fails: vLLM sizes its KV cache from memory free AT
# PROFILING TIME, so three engines profiling at once each see the others'
# allocations and two die with "No available memory for the cache blocks".
# Staggering startup costs ~2 min and removes the race entirely. Concurrency
# during serving - which is the part that saves wall-clock - is unaffected.
set -uo pipefail
cd "$(dirname "$0")/.."
GAMES=${GAMES:-"dc22 ka59 bp35 g50t cd82 sc25"}
STEPS=${STEPS:-120}; K=${K:-3}; SEED=${SEED:-1}
declare -A PORT=([r1]=8001 [r2]=8002 [r3]=8003)

up_one() { # $1=rung — waits for THIS rung's own process, not "any vllm"
  curl -sf "http://127.0.0.1:${PORT[$1]}/v1/models" >/dev/null 2>&1 && { echo "$1 already up"; return 0; }
  bash scripts/vllm_ladder.sh up "$1"
  for i in $(seq 1 60); do
    curl -sf "http://127.0.0.1:${PORT[$1]}/v1/models" >/dev/null 2>&1 && { echo "$1 up after ${i}0s"; return 0; }
    pgrep -f "serve Qwen/Qwen3.5-.*--port ${PORT[$1]}" >/dev/null || {
      echo "!! $1 died during startup:"; grep -m2 "ValueError\|RuntimeError\|Error:" /tmp/vllm-ladder/$1.log | tail -2; return 1; }
    sleep 10
  done
  echo "!! $1 timed out"; return 1
}

run_rung() { # $1=rung $2=REGIONS
  for g in $GAMES; do
    echo "-- $1 on $g (REGIONS=$2) $(date -Is) --"
    OPERATION_MODE=OFFLINE REGIONS=$2 uv run python scripts/run_probe_replay.py \
      "$g" "$STEPS" "$K" "$SEED" "$1" 2>&1 | grep -E "^$1 |base rate|not up"
  done
}

LIVE=()
for r in r1 r2 r3; do up_one "$r" && LIVE+=("$r"); done
echo "serving: ${LIVE[*]}"; free -g | sed -n 2p
for r in "${LIVE[@]}"; do
  reg=0; [ "$r" = "r1" ] && reg=1     # r1 keeps regions: the free check
  run_rung "$r" "$reg" > /tmp/leg-$r.log 2>&1 &
done
wait
for r in "${LIVE[@]}"; do echo "--- $r ---"; cat /tmp/leg-$r.log; done
echo "########## PHASE 2 DONE $(date -Is) ##########"
