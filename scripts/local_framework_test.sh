#!/usr/bin/env bash
# Local end-to-end under the REAL framework: gateway (competition mode) + main.py online, 25 threads.
set -u
SC=/tmp/claude-1000/-home-raoulbia-projects-misc-kaggle-arc-agi/ad997d9f-57d1-492c-83b1-f7ef507cc79b/scratchpad
A=$SC/swarmtest/ARC-AGI-3-Agents; DS=/home/raoulbia/projects-misc/kaggle-arc-agi/submission/dataset/arc-action-economy-assets
PY=/home/raoulbia/.python-vllm-custom/bin/python; TAG=${1:-fw}
cd "$A" || exit 1
if ! curl -s -m 2 -H "X-API-Key: test-key-123" http://127.0.0.1:8001/api/games | grep -q game_id; then
  OPERATION_MODE=OFFLINE ENVIRONMENTS_DIR=$SC/comp/bundle/environment_files setsid nohup $PY -u gateway.py > gateway.log 2>&1 &
  for i in $(seq 1 30); do curl -s -m 2 -H "X-API-Key: test-key-123" http://127.0.0.1:8001/api/games | grep -q game_id && break; sleep 2; done
fi
env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ARC_AE_PKG=/home/raoulbia/projects-misc/kaggle-arc-agi/src ARC_MODEL_PATH=$DS/qwen2.5-3b \
    ARC_BUDGET_S=295 ARC_MODEL_SLOTS=1 MPLBACKEND=agg $PY -u main.py --agent myagent > mainpy_$TAG.log 2>&1
L=mainpy_$TAG.log
grep -aoE "base model loaded[^\"]{0,80}|model slot YES[^\"]{0,40}|barrier released[^\"]{0,80}|\[agent\] [a-z0-9-]+: (trained|explore)[^\"]{0,140}|training skipped[^\"]{0,120}|total_levels_completed[^,]{0,12}" "$L" | sort | uniq -c | sort -rn | head -12
grep -aoE "\"score\": [0-9.]+" "$L" | head -1
cp "$L" /home/raoulbia/projects-misc/kaggle-arc-agi/results/logs/framework_test_$TAG.log
echo "LOCAL FRAMEWORK TEST DONE"
