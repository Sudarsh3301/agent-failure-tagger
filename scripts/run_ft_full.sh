#!/bin/bash
# Full LoRA fine-tune, seed 0: 2 passes, no kill rule (monitor only), heads lr 1e-3 unfrozen, cap 8192, fla Triton conv.
# Usage: bash scripts/run_ft_full.sh --sanity   (step-0 check, then exit)   |   bash scripts/run_ft_full.sh   |   add --resume after a crash
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor
mkdir -p ~/afm/runs/ft_full_s0
python scripts/train_p3.py --seed 0 --cap 8192 --epochs 2 --no-kill --fla-conv --lr-lora 1e-4 --lr-head 1e-3 --freeze-heads 0 --sched cosine --dev-mult 2 --ww-no-gate \
  --eval-at 845,1690,2535 --ckpt-dir ~/afm/runs/ft_full_s0 --json ft_full_s0_train.json --max-seconds 999999 "$@" 2>&1 | grep --line-buffered -v Warning | tee -a results/ft_full_s0.log
