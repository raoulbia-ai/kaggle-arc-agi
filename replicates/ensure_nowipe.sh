#!/bin/bash
G=/home/raoulbia/projects-misc/kaggle-arc-agi/replicates/nowipe
[ -f $G/RUNNER_FINISHED ] && exit 0
export PATH="/home/raoulbia/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
if [ -f $G/runner.pid ] && kill -0 "$(cat $G/runner.pid)" 2>/dev/null; then exit 0; fi
cd $G && (setsid nohup python3 /home/raoulbia/projects-misc/kaggle-arc-agi/replicates/saverun_cell.py --name nowipe --kernel-dir /home/raoulbia/projects-misc/kaggle-arc-agi/local/kaggle-runs/nowipe_kaggle --kernel raoulbiagioni/taaf-duck-nowipe-flashnext --out /home/raoulbia/projects-misc/kaggle-arc-agi/local/kaggle-runs/nowipe_kaggle/saverun_output --after /home/raoulbia/projects-misc/kaggle-arc-agi/replicates/control/status.json >> $G/runner.log 2>&1 < /dev/null & echo $! > $G/runner.pid)
echo "$(date -Is) watchdog (re)started nowipe runner pid $(cat $G/runner.pid)" >> $G/runner.log
