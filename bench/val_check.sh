#!/bin/bash
export PYTHONSAFEPATH=1; source ~/afm/.venv/bin/activate; export PYTHONUTF8=1; cd /mnt/d/repo/agent-failure-monitor
for m in orig opt; do python bench/val_check.py $m 2>&1 | grep -v -E "Loading weights|Fetching" ; done
python bench/val_check.py stats 2>&1
