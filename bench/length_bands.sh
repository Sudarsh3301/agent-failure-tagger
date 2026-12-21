#!/bin/bash
# usage: length_bands.sh base|graphs  -> results/length_bands_MODE.{json,log}; both log GPU power/clock to results/gpu_power_MODE.csv
export PYTHONSAFEPATH=1; source ~/afm/.venv/bin/activate; export PYTHONUTF8=1; cd /mnt/d/repo/agent-failure-monitor
SMI=$(command -v nvidia-smi || echo /usr/lib/wsl/lib/nvidia-smi)
$SMI --query-gpu=timestamp,power.draw,clocks.sm,temperature.gpu --format=csv -lms 500 > results/gpu_power_$1.csv & SP=$!
python bench/length_bands.py "$1" 2>&1 | grep -v -E "Loading weights|Fetching" | tee results/length_bands_$1.log
kill $SP
