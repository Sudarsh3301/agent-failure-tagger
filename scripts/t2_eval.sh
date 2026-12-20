#!/bin/bash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1 HF_HOME=~/afm/hf
cd /mnt/d/repo/agent-failure-monitor/scripts
python t2_eval.py "$1" 2>&1 | grep --line-buffered -v -E "Warning|Loading weights|causal_conv1d|Fetching" | tee ../results/t2_$1.log
