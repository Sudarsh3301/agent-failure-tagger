#!/bin/bash
# usage: ft_ship.sh fit | test   (WSL venv, GPU); log -> results/ft_ship_<mode>.log
source ~/afm/.venv/bin/activate
export HF_HOME=~/afm/hf PYTHONUTF8=1 PYTHONUNBUFFERED=1
cd /mnt/d/repo/agent-failure-monitor/scripts
python ft_ship.py "$1" 2>&1 | grep --line-buffered -v -E "Warning|Loading weights|causal_conv1d" | tee ../results/ft_ship_$1.log
