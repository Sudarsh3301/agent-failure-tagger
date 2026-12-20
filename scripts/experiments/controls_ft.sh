#!/bin/bash
source ~/afm/.venv/bin/activate
cd /mnt/d/repo/agent-failure-monitor/scripts
python controls_ft.py 2>&1 | tee /tmp/controls_ft.log
