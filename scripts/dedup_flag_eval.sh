#!/bin/bash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor/scripts
python dedup_flag_eval.py 2>&1 | grep -v Warning | tee ../results/dedup_flag_eval.log
