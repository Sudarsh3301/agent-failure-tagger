#!/bin/bash
source ~/afm/.venv/bin/activate; export PYTHONUTF8=1; cd /mnt/d/repo/agent-failure-monitor
mkdir -p results; python bench/harness.py "$@" 2>&1 | tee -a results/bench_harness.log
