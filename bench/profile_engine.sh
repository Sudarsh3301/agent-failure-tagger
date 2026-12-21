#!/bin/bash
export PYTHONSAFEPATH=1; source ~/afm/.venv/bin/activate; export PYTHONUTF8=1; cd /mnt/d/repo/agent-failure-monitor
python bench/profile_engine.py 2>&1 | tee results/profile_engine.log
