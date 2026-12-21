#!/bin/bash
source ~/afm/.venv/bin/activate; export PYTHONUTF8=1; cd /mnt/d/repo/agent-failure-monitor
python -c "import sys,runpy; sys.path[0]=''; runpy.run_path('bench/profile.py', run_name='__main__')" 2>&1 | tee results/profile_run.log
