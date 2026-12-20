#!/bin/bash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor
python scripts/head_sweep.py "$@" 2>&1 | grep --line-buffered -v Warning | tee results/head_sweep.log
