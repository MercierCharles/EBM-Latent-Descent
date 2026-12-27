#!/bin/bash
# Batch 5: GSM8K EBM training + selective prediction on multiple checkpoints
set -e
cd "$(dirname "$0")/.."
export HIP_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

GSM_CACHE="data/ebm_qwen06b_L22_gsm8k_4k.pt"
MH_CACHE="data/ebm_qwen06b_L22_multihopD4_8k.pt"

echo "=== GSM8K: EBM baseline (direct no-CoT) ==="
uv run --no-sync latent-ebm \
  --task gsm8k --train-samples 4000 --eval-samples 512 \
  --train-steps 2000 --batch-size 16 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 --w-cd 0.1 \
  --w-onpolicy-margin 0.0 --unroll-steps 8 --step-size 0.1 \
  --cache-path $GSM_CACHE \
  --k-grid 0,1,2,4,8,16 --eps-grid 0.5,0.8,1.2 \
  --exp-tag gsm8k-baseline 2>&1 || echo "GSM8K baseline failed"

echo "=== SELECTIVE PREDICTION: baseline-no-onpolicy checkpoint (K=8) ==="
uv run --no-sync python experiments/selective_prediction.py \
  --cache $MH_CACHE \
  --checkpoint runs/20261226-011155-baseline-no-onpolicy-multihop/ebm.pt \
  --k 8 --eps 0.5 \
  --output runs/selective_pred_baseline_k8.json 2>&1 || echo "SKIP"

echo "=== SELECTIVE PREDICTION: process-w1.0-s0.05 checkpoint (K=16) ==="
uv run --no-sync python experiments/selective_prediction.py \
  --cache $MH_CACHE \
  --checkpoint runs/20261226-005901-process-w1.0-s0.05-multihop/ebm.pt \
  --k 16 --eps 0.5 \
  --output runs/selective_pred_process_k16.json 2>&1 || echo "SKIP"

echo "=== BATCH 5 DONE ==="