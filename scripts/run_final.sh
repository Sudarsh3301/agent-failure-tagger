#!/bin/bash
# usage: bash run_final.sh final_fit.py  (WSL venv)
source ~/afm/.venv/bin/activate
export HF_HOME=~/afm/hf PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor/scripts
python "$@" 2>&1 | tee ../results/$(basename $1 .py).log
