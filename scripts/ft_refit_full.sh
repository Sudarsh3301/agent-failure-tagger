#!/bin/bash
# Refit heads on features from the full 2-pass fine-tune (ft_full_s0, fla conv). usage: ft_refit_full.sh extract | eval
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor
TAG=${2:-last}; OUT=${3:-ft_full_refit}
A="--ckpt-dir ~/afm/runs/ft_full_s0 --tag $TAG --cap 8192 --fla-conv --out $OUT"
if [ "$1" = "extract" ]; then python scripts/ft_refit.py $A --extract-only 2>&1 | grep --line-buffered -v Warning | tee ~/afm/runs/ft_full_s0/refit_extract_$TAG.log
else python scripts/ft_refit.py $A 2>&1 | grep --line-buffered -v Warning | tee ~/afm/runs/ft_full_s0/refit_eval_$TAG.log; fi
