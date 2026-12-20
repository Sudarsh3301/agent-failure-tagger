#!/bin/bash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor/scripts
python eval_v3.py 2>&1 | grep --line-buffered -v Warning | tee ../results/eval_v3.log
