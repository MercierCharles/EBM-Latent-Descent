#!/bin/bash
# Batch 2: Deep supervision + high DSM + small step size + multi-slot
set -e
cd "$(dirname "$0")/.."
export HIP_VISIBLE_DEVICES=0

CACHE="data/ebm_qwen06b_L22_multihopD4_8k.pt"
CACHE_STEPS="data/ebm_qwen06b_L22_multihopD4_8k_steps.pt"
COMMON="--train-samples 8000 --eval-samples 512 --k-grid 0,1,2,4,8,16,30 --eps-grid 0.5,0.8,1.2"

echo "=== EXP 5: Deep supervision w=1.0, step_size=0.1 ==="
uv run --no-sync latent-ebm $COMMON --cache-path $CACHE \
  --train-steps 2000 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 --w-cd 0.1 \
  --w-deep-supervision 1.0 --deep-supervision-decay 1.0 \
  --w-onpolicy-margin 0.0 --w-process 0.0 \
  --unroll-steps 8 --step-size 0.1 \
  --exp-tag deepsup-w1.0-s0.1

echo "=== EXP 6: High DSM w=2.0 + small step 0.05 + deep sup 0.5 ==="
uv run --no-sync latent-ebm $COMMON --cache-path $CACHE \
  --train-steps 2000 \
  --w-coda-ce 1.0 --w-dsm 2.0 --w-contrastive 0.2 --w-cd 0.1 \
  --w-deep-supervision 0.5 \
  --w-onpolicy-margin 0.0 --w-process 0.0 \
  --unroll-steps 8 --step-size 0.05 \
  --exp-tag dsm2.0-deepsup0.5-s0.05

echo "=== EXP 7: Multi-slot M=4, deep supervision ==="
uv run --no-sync python experiments/run_multislot.py \
  --cache $CACHE --num-slots 4 --train-steps 2000 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 \
  --w-deep-supervision 1.0 \
  --unroll-steps 8 --step-size 0.1 \
  --k-grid 0,1,2,4,8,16 --eps-grid 0.5,0.8,1.2 \
  --exp-tag multislot-m4-deepsup

echo "=== EXP 8: Multi-slot M=8, deep supervision ==="
uv run --no-sync python experiments/run_multislot.py \
  --cache $CACHE --num-slots 8 --train-steps 2000 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 \
  --w-deep-supervision 1.0 \
  --unroll-steps 8 --step-size 0.1 \
  --k-grid 0,1,2,4,8,16 --eps-grid 0.5,0.8,1.2 \
  --exp-tag multislot-m8-deepsup

echo "=== BATCH 2 DONE ==="