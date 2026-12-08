#!/bin/bash
# cron watchdog for qwen38/stage_runner_q38.py: restart if its PID is gone and it has not finished.
G=/home/raoulbia/projects-misc/kaggle-arc-agi/qwen38
[ -f $G/RUNNER_FINISHED ] && exit 0
export PATH="/home/raoulbia/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
if [ -f $G/runner.pid ] && kill -0 "$(cat $G/runner.pid)" 2>/dev/null; then exit 0; fi
cd $G && setsid nohup python3 $G/stage_runner_q38.py >> $G/runner.log 2>&1 < /dev/null & echo $! > $G/runner.pid
echo "$(date -Is) watchdog (re)started runner pid $(cat $G/runner.pid)" >> $G/runner.log
