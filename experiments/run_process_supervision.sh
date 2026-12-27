#!/bin/bash
# Run EBM process supervision experiments sequentially on GPU.
set -e
cd "$(dirname "$0")/.."
export HIP_VISIBLE_DEVICES=0

CACHE="data/ebm_qwen06b_L22_multihopD4_8k_steps.pt"
COMMON="--train-samples 8000 --eval-samples 512 --cache-path $CACHE --k-grid 0,1,2,4,8,16,30 --eps-grid 0.5,0.8,1.2"

echo "=== EXP 1: Process supervision w=1.0, step_size=0.2 (default) ==="
uv run --no-sync latent-ebm $COMMON \
  --train-steps 2000 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 --w-cd 0.1 \
  --w-process 1.0 --w-onpolicy-margin 0.0 \
  --unroll-steps 8 \
  --exp-tag process-w1.0-s0.2

echo "=== EXP 2: Process supervision w=1.0, step_size=0.05 (finer steps) ==="
uv run --no-sync latent-ebm $COMMON \
  --train-steps 2000 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 --w-cd 0.1 \
  --w-process 1.0 --w-onpolicy-margin 0.0 \
  --unroll-steps 8 --step-size 0.05 --process-step-size 0.05 \
  --exp-tag process-w1.0-s0.05

echo "=== EXP 3: Process supervision w=3.0, step_size=0.05, deeper unroll ==="
uv run --no-sync latent-ebm $COMMON \
  --train-steps 2000 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 --w-cd 0.1 \
  --w-process 3.0 --w-onpolicy-margin 0.0 \
  --unroll-steps 12 --step-size 0.05 --process-step-size 0.05 \
  --exp-tag process-w3.0-s0.05-u12

echo "=== EXP 4: Baseline repeat (no process, no onpolicy) for fair comparison ==="
uv run --no-sync latent-ebm $COMMON \
  --train-steps 2000 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 --w-cd 0.1 \
  --w-process 0.0 --w-onpolicy-margin 0.0 \
  --unroll-steps 8 \
  --exp-tag baseline-no-onpolicy

echo "=== ALL EXPERIMENTS DONE ==="