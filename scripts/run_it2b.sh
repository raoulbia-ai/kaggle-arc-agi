#!/usr/bin/env bash
set -u
PY=/home/raoulbia/.python-vllm-custom/bin/python
cd /home/raoulbia/projects-misc/kaggle-arc-agi || exit 1
while ps -eo cmd --no-headers | grep -qE "^(bash scripts/run_it2.sh|${PY})"; do sleep 30; done
"$PY" -u scripts/reselect_dev.py it2 > results/logs/reselect_it2b.log 2>&1
echo done
