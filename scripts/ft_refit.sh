#!/bin/bash
# usage: ft_refit.sh extract | eval
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor
mkdir -p ~/afm/runs/ft_s0
if [ "$1" = "extract" ]; then
  python scripts/ft_refit.py --extract-only 2>&1 | grep --line-buffered -v Warning | tee ~/afm/runs/ft_s0/refit_extract.log
else
  python scripts/ft_refit.py 2>&1 | grep --line-buffered -v Warning | tee ~/afm/runs/ft_s0/refit_eval.log
fi
