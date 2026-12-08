#!/bin/bash
G=/home/raoulbia/projects-misc/kaggle-arc-agi/replicates/selwipe2
[ -f $G/RUNNER_FINISHED ] && exit 0
export PATH="/home/raoulbia/.local/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
if [ -f $G/runner.pid ] && kill -0 "$(cat $G/runner.pid)" 2>/dev/null; then exit 0; fi
cd $G && (setsid nohup python3 /home/raoulbia/projects-misc/kaggle-arc-agi/replicates/saverun_cell.py --name selwipe2 --kernel-dir /home/raoulbia/projects-misc/kaggle-arc-agi/local/kaggle-runs/selwipe_kaggle --kernel raoulbiagioni/taaf-duck-selwipe-flashnext --out /home/raoulbia/projects-misc/kaggle-arc-agi/local/kaggle-runs/selwipe_kaggle/saverun_output_v2 >> $G/runner.log 2>&1 < /dev/null & echo $! > $G/runner.pid)
echo "$(date -Is) watchdog (re)started selwipe2 runner pid $(cat $G/runner.pid)" >> $G/runner.log
