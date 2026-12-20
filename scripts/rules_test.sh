#!/bin/bash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor/scripts
python rules_test.py --check 2>&1 | grep -v Warning
