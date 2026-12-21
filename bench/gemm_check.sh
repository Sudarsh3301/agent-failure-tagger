#!/bin/bash
export PYTHONSAFEPATH=1; source ~/afm/.venv/bin/activate; export PYTHONUTF8=1; cd /mnt/d/repo/agent-failure-monitor
python bench/gemm_check.py 2>&1 | tee results/gemm_check.log
