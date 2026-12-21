#!/bin/bash
# usage: eng.sh NAME [flags]   -> results/engine_NAME.log
export PYTHONSAFEPATH=1; source ~/afm/.venv/bin/activate; export PYTHONUTF8=1; cd /mnt/d/repo/agent-failure-monitor
N=$1; python bench/engine_bench.py "$@" 2>&1 | tee results/engine_$N.log
