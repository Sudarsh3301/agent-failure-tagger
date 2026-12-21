#!/bin/bash
export PYTHONSAFEPATH=1; source ~/afm/.venv/bin/activate; export PYTHONUTF8=1; cd /mnt/d/repo/agent-failure-monitor
{ python bench/val_check.py optg 2>&1 | grep -v -E "Loading weights|Fetching"; python bench/val_check.py stats optg 2>&1; } | tee results/graphs_val_check.log
