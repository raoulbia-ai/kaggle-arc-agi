#!/bin/bash
# Detached local smoke of the episode-ledger harness: wait for the local vLLM server, run bp35 for 12 min, record the exit.
G=/home/raoulbia/projects-misc/kaggle-arc-agi/ledger; H=/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness/ARC3-Inference-ledger
export PATH="/home/raoulbia/.local/bin:$PATH"; cd $H
n=0; until curl -sf http://127.0.0.1:1234/v1/models >/dev/null || [ $n -ge 360 ]; do sleep 5; n=$((n+1)); done
curl -sf http://127.0.0.1:1234/v1/models >/dev/null || { echo "SERVER NOT UP after 30 min $(date +%T)" > $G/SMOKE_EXIT; exit 2; }
echo "server ready $(date +%T)" > $G/smoke_progress.txt
make interactive ENVIRONMENTS_DIR=/home/raoulbia/projects-misc/kaggle-arc-agi/environment_files EXPERIMENTS_DIR=/home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness/experiments GAME=bp35-0a0ad940 N_PASSES=1 MAX_RUNTIME_MINUTES=12 CONCURRENT_JOBS=1 RUN_NAME=ledger_smoke > /home/raoulbia/projects-misc/kaggle-arc-agi/local/duck-harness/ledger_smoke.log 2>&1 < /dev/null
echo "SMOKE-EXIT $? $(date +%T)" > $G/SMOKE_EXIT
