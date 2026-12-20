#!/bin/bash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor/scripts
python wwp_build.py 2>&1 | grep -v Warning | tee ../results/wwp_gate.log
