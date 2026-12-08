#!/usr/bin/env bash
# Run one ladder leg end-to-end: bring up a single rung (stopping the others
# so its memory budget fits), pre-flight it, then replay the three recorded
# probe episodes against it.
#
# One model resident at a time is the whole point of record-then-replay: the
# probe questions come from a recording, so rungs never need to co-exist.
#
# Usage: scripts/ladder_leg.sh <rung> [port]
set -uo pipefail
cd "$(dirname "$0")/.."
RUNG=${1:?rung required}
PORT=${2:-}
[ -n "$PORT" ] || PORT=$(awk -v r="$RUNG" '$1==r{print $2}' <(sed -n '/^RUNGS=(/,/^)/p' scripts/vllm_ladder.sh | tr -d '"'))
# Certified games only (F12): baseline MCC +0.10..+0.56 on every one of 3
# seeds. ls20/ft09/tn36 are excluded - none of them can measure anything.
GAMES=${GAMES:-"dc22 ka59 bp35 g50t cd82 sc25"}
STEPS=${STEPS:-120}; K=${K:-3}; SEED=${SEED:-1}

echo "=== leg $RUNG on :$PORT  $(date -Is) ==="

echo "-- stopping every other rung (memory) --"
# Only stop OTHERS: if the target is already serving, reloading it costs ~3 min
# of CUDA-graph compilation for nothing.
for other in r1 r2 r3 r4 r5; do
  [ "$other" = "$RUNG" ] && continue
  bash scripts/vllm_ladder.sh down "$other" >/dev/null 2>&1
done
sleep 5
free -g | sed -n 2p | awk '{print "free after shutdown: "$7"GB"}'

echo "-- starting $RUNG --"
bash scripts/vllm_ladder.sh up "$RUNG"

# Loading a 27B+ is minutes of CUDA-graph compilation; wait, but bound it and
# surface a dead server rather than hanging forever.
for i in $(seq 1 90); do
  curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 && { echo "server up after ${i}0s"; break; }
  if ! pgrep -f "vllm serve" >/dev/null; then echo "!! FAILED: vllm process died"; tail -25 /tmp/vllm-ladder/$RUNG.log; exit 1; fi
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1 || { echo "!! FAILED: server never came up"; tail -25 /tmp/vllm-ladder/$RUNG.log; exit 1; }

echo "-- pre-flight (required before any sweep) --"
OPERATION_MODE=OFFLINE TRANSPORT=vllm VLLM_URL="http://127.0.0.1:$PORT/v1" \
  uv run python scripts/preflight.py "$RUNG" ls20 4 "$K" 2>&1 | tail -20

for g in $GAMES; do
  echo "-- replay $RUNG on $g ($STEPS points, K=$K, seed=$SEED) $(date -Is) --"
  OPERATION_MODE=OFFLINE uv run python scripts/run_probe_replay.py "$g" "$STEPS" "$K" "$SEED" "$RUNG" 2>&1 | tail -8
done
echo "=== leg $RUNG DONE $(date -Is) ==="
