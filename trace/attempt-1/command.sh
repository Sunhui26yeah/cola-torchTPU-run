#!/bin/bash
# Attempt 1 (smoke) on the TPU VM issta-v5e1 (v5e-1, TorchTPU 0.3.0): the ORIGINAL code, unmodified, same caps and seed as trace/gpu_smoke.
# Working directory: ~/cola at the head of branch attempt-1 (code identical to commit 1).
# = scripts/cola_scripts/cola60m.sh's torchrun line (DEVICE=0, CONFIG_NAME=cola_60m, LR=0.006, WD=0.01, GC=0.5, BZ=64 (L4 memory; see below),
#   WU=2000), run in the foreground, with smoke caps only: --num_training_steps 60 --eval_every 50 --save_every 50.
# --batch_size 64: the per-GPU micro-batches of 256 and 128 OOM on the 24 GB L4 ([E8]); gradient accumulation 8 keeps the global batch 512.
# WANDB_MODE=offline: no W&B account; metrics are written to the local wandb/ run directory instead.
cd ~/cola && git checkout -q attempt-1 && git pull -q origin attempt-1
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=0   # as in the original script; no effect on the TPU
~/venv_cola_tpu/bin/torchrun --standalone --nproc-per-node=1 --master-port=29511 main.py \
    --model_type cola \
    --model_config cola_configs/cola_60m.json \
    --lr 0.006 \
    --optimizer adamw \
    --batch_size 64 \
    --total_batch_size 512 \
    --num_training_steps 60 \
    --warmup_steps 2000 \
    --weight_decay 0.01 \
    --dtype bfloat16 \
    --eval_every 50 \
    --save_every 50 \
    --grad_clipping 0.5 \
    --run_name cola_60m-LR-0.006-smoke \
    --save_dir ~/runs/attempt-1/checkpoints
