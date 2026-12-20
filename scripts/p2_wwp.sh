#!/bin/bash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor/scripts
python p2_wwp.py "$@" 2>&1 | grep --line-buffered -v Warning | tee ../results/p2.log
