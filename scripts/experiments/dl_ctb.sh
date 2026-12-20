#!/bin/bash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor/scripts
nohup python dl_ctb.py > ../results/dl_ctb.log 2>&1 &
sleep 60; tail -5 ../results/dl_ctb.log; du -sh ../local/data/CodeTraceBench/bench_artifacts
