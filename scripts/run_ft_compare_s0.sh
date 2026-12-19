#!/bin/bash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor
python scripts/ft_compare.py --ckpt-dir ~/afm/runs/ft_s0 --tag last --out ft_run_s0 2>&1 | grep -v Warning | tail -45 > ~/afm/runs/ft_s0/compare.log
