#!/bin/bash
# usage: p2_extract.sh smoke | full | test   (run with nohup; log in ../results)
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor/scripts
if [ "$1" = "smoke" ]; then
  python p2_extract.py --limit 50 --out ~/afm/runs/ft_full_s0/feats_wwp2_smoke.pkl 2>&1 | grep --line-buffered -v Warning | tee ../results/p2_extract_smoke.log
elif [ "$1" = "test" ]; then
  python p2_extract.py --test --out ~/afm/runs/ft_full_s0/feats_last_cap8192_wwp2_test.pkl 2>&1 | grep --line-buffered -v Warning | tee ../results/p2_extract_wwp2_test.log
else
  python p2_extract.py 2>&1 | grep --line-buffered -v Warning | tee ../results/p2_extract.log
fi
