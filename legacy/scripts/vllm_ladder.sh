#!/usr/bin/env bash
# Serve capability-ladder rungs on the DGX Spark via vLLM.
#
# Design notes for this box (GB10, 128 GB UNIFIED memory shared with the OS
# and with ollama):
#   * --gpu-memory-utilization is a FRACTION OF TOTAL, and vLLM reserves it
#     up front. Budgets below are deliberately conservative so ollama keeps
#     room (kaggriculture serves qwen3.8:27b ~17 GB there).
#   * One server per model, one port per rung, so paired probes can query
#     several rungs concurrently (PRD 5.1d).
#   * HF_HUB_OFFLINE=1: never re-hit the network once weights are cached.
#
# Usage:
#   scripts/vllm_ladder.sh up   r1 [r2 ...]   # start named rungs
#   scripts/vllm_ladder.sh down [r1 ...]      # stop (all if unnamed)
#   scripts/vllm_ladder.sh status
set -uo pipefail

VLLM=~/.python-vllm-custom/bin/vllm
LOGDIR=${LOGDIR:-/tmp/vllm-ladder}; mkdir -p "$LOGDIR"

#        name      port  hf-repo                    mem-fraction  max-len
# Qwen3.5 are HYBRID (mamba + attention). The mamba state cache is sized from
# leftover memory and must provide >= max_num_seqs cache lines, else warmup
# dies on `assert num_cache_lines >= batch`. So: cap concurrency (we only ever
# need K samples at once) and keep budgets off the floor.
MAX_SEQS=${MAX_SEQS:-16}
TOTAL_GB=${TOTAL_GB:-128}

# --gpu-memory-utilization is a PER-INSTANCE budget: fraction x TOTAL is what
# THIS server takes, and it must fit inside currently FREE memory. vLLM says so
# explicitly on failure:
#   "Free memory on device (38.56/121.69 GiB) on startup is less than desired
#    GPU memory utilization (0.77, 93.7 GiB)"
# So: frac = want_GB / TOTAL, and refuse to start if want_GB exceeds free.
# (Budgets must also leave the model's weights room plus KV cache and CUDA
# overhead; too tight a budget dies later with a NEGATIVE KV cache size.)
#        name  port  hf-repo                  want-GB  max-len
RUNGS=(
  "r1  8001  Qwen/Qwen3.5-2B         14  8192"
  "r2  8002  Qwen/Qwen3.5-4B         18  8192"
  "r3  8003  Qwen/Qwen3.5-9B         30  8192"
  "r4  8004  Qwen/Qwen3.5-27B        70  8192"
  "r5  8005  Qwen/Qwen3.5-35B-A3B    82  8192"
)

used_gb() { free -g | sed -n 2p | awk '{print $3}'; }
free_gb() { free -g | sed -n 2p | awk '{print $7}'; }
frac_for() { # $1 = wanted GB -> fraction of TOTAL for THIS instance
  awk -v w="$1" -v t="$TOTAL_GB" 'BEGIN{printf "%.2f", w/t}'
}

row() { for r in "${RUNGS[@]}"; do set -- $r; [ "$1" = "$2x" ] && :; done; }
find_rung() { for r in "${RUNGS[@]}"; do set -- $r; if [ "$1" = "$1" ] && [ "$1" = "$2" ]; then :; fi; done; }

get() { # $1=name -> echoes "port repo mem maxlen"
  for r in "${RUNGS[@]}"; do set -- $r
    if [ "$1" = "$TARGET" ]; then echo "$2 $3 $4 $5"; return 0; fi
  done; return 1
}

up() {
  for TARGET in "$@"; do
    read -r port repo want maxlen <<<"$(get)" || { echo "unknown rung: $TARGET"; continue; }
    if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null 2>&1; then
      echo "$TARGET already up on :$port"; continue; fi
    avail=$(free_gb)
    if [ "$want" -gt "$(( avail * 9 / 10 ))" ]; then
      echo "SKIP $TARGET: wants ${want}GB but only ${avail}GB free — stop another rung first"; continue; fi
    mem=$(frac_for "$want")
    echo "starting $TARGET ($repo) on :$port  want=${want}GB free=${avail}GB -> util=$mem"
    HF_HUB_OFFLINE=1 nohup "$VLLM" serve "$repo" \
      --port "$port" --served-model-name "$TARGET" \
      --gpu-memory-utilization "$mem" --max-model-len "$maxlen" \
      --max-num-seqs "$MAX_SEQS" \
      > "$LOGDIR/$TARGET.log" 2>&1 &
  done
}

down() {
  local names=("$@")
  if [ ${#names[@]} -eq 0 ]; then
    pkill -f "vllm serve" && echo "stopped all vllm servers" || echo "none running"
    return
  fi
  for TARGET in "${names[@]}"; do
    read -r port repo mem maxlen <<<"$(get)" || continue
    pkill -f "serve $repo" && echo "stopped $TARGET" || echo "$TARGET not running"
  done
}

status() {
  echo "rung  port  state       model"
  for r in "${RUNGS[@]}"; do set -- $r
    if curl -sf "http://127.0.0.1:$2/v1/models" >/dev/null 2>&1; then st="UP     "; else st="down   "; fi
    printf "%-5s %-5s %s %s\n" "$1" "$2" "$st" "$3"
  done
  echo
  echo "ollama (untouched): $(systemctl is-active ollama), $(ollama ps 2>/dev/null | tail -n +2 | wc -l) model(s) loaded"
}

cmd=${1:-status}; shift || true
case "$cmd" in
  up) up "$@" ;;
  down) down "$@" ;;
  status) status ;;
  *) echo "usage: $0 {up|down|status} [rung...]"; exit 1 ;;
esac
