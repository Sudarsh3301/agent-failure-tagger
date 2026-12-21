#!/bin/bash
# usage: make_speed_visuals.sh [--only barcode|launches|roofline|race|xray]
export PYTHONSAFEPATH=1; source ~/afm/.venv/bin/activate; export PYTHONUTF8=1; cd /mnt/d/repo/agent-failure-monitor/local/publish
[ -f results/speed_visuals_data.json ] || python scripts/make_speed_visuals.py --export /mnt/d/repo/agent-failure-monitor
python scripts/make_speed_visuals.py "$@" 2>&1 | grep -v Warning
