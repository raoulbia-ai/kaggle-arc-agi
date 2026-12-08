#!/bin/bash
# cron watchdog (every 10 min): relaunch the xgpt pipeline detached if it is not alive and not finished.
ROOT=/home/raoulbia/projects-misc/kaggle-arc-agi/local/xgpt
[ -f $ROOT/FINISHED ] && exit 0
[ -f $ROOT/frozen_config.json ] || exit 0
if [ -f $ROOT/pipeline.pid ] && kill -0 "$(cat $ROOT/pipeline.pid)" 2>/dev/null; then exit 0; fi
cd /home/raoulbia/projects-misc/kaggle-arc-agi/xgpt || exit 1
setsid nohup /usr/bin/python3 pipeline.py >> $ROOT/pipeline.stdout 2>&1 < /dev/null &
echo "$(date -Is) watchdog relaunched pipeline (pid $!)" >> $ROOT/watchdog.log
