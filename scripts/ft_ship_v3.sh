#!/bin/bash
# usage: ft_ship_v3.sh fit | dry | test   (WSL venv, CPU: all features are cached); log -> results/ft_ship_v3_<mode>.log (test: results/ft_ship_v3.log)
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1 PYTHONUNBUFFERED=1
cd /mnt/d/repo/agent-failure-monitor/scripts
LOG=../results/ft_ship_v3_$1.log; [ "$1" = "test" ] && LOG=../results/ft_ship_v3.log; [ "$1" = "dry" ] && LOG=../local/scratch_pkg_dry.log
python ft_ship_v3.py "$1" 2>&1 | grep --line-buffered -v -E "Warning|Loading weights|causal_conv1d" | tee "$LOG"
