#!/bin/bash
# LoRA fine-tune, seed 0. Add --resume after a dropped connection.
source ~/afm/.venv/bin/activate
export PYTHONUTF8=1
cd /mnt/d/repo/agent-failure-monitor
mkdir -p ~/afm/runs/ft_s0
python scripts/train_p3.py --seed 0 --cap 6144 --lr-lora 1e-4 --lr-head 1e-4 --freeze-heads 150 --sched cosine --dev-mult 3 --ww-no-gate --eval-at 300,600 --ckpt-dir ~/afm/runs/ft_s0 --json ft_run_s0_train.json --max-seconds 999999 $@ 2>&1 | grep --line-buffered -v Warning | tee -a results/ft_run_s0.log
