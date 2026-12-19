#!/bin/bash
# usage: run_tt.sh [tag_trace args]   (WSL venv, GPU)
source ~/afm/.venv/bin/activate
export HF_HOME=~/afm/hf PYTHONUTF8=1 PYTHONUNBUFFERED=1
cd /mnt/d/repo/agent-failure-monitor/scripts
python tag_trace.py "$@" 2>&1 | grep --line-buffered -v -E "Warning|Loading weights|causal_conv1d|Fetching"
