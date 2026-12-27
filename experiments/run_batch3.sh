#!/bin/bash
# Batch 3: Multi-slot (no deep sup) + score_cos diagnostic + selective prediction + GSM8K
set -e
cd "$(dirname "$0")/.."
export HIP_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CACHE="data/ebm_qwen06b_L22_multihopD4_8k.pt"

echo "=== EXP 7b: Multi-slot M=4, NO deep supervision, batch=8 ==="
uv run --no-sync python experiments/run_multislot.py \
  --cache $CACHE --num-slots 4 --train-steps 2000 --batch-size 8 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 \
  --w-deep-supervision 0.0 \
  --unroll-steps 8 --step-size 0.1 \
  --k-grid 0,1,2,4,8,16 --eps-grid 0.5,0.8,1.2 \
  --exp-tag multislot-m4-nods

echo "=== EXP 8b: Multi-slot M=8, NO deep supervision, batch=8 ==="
uv run --no-sync python experiments/run_multislot.py \
  --cache $CACHE --num-slots 8 --train-steps 2000 --batch-size 8 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 \
  --w-deep-supervision 0.0 \
  --unroll-steps 8 --step-size 0.1 \
  --k-grid 0,1,2,4,8,16 --eps-grid 0.5,0.8,1.2 \
  --exp-tag multislot-m8-nods

echo "=== DIAG: score_cos analysis on best checkpoint (EXP 5 deep sup) ==="
uv run --no-sync python experiments/diagnose_score_cos.py \
  --cache $CACHE \
  --checkpoint runs/20261226-013457-deepsup-w1.0-s0.1-multihop/ebm.pt \
  --n-samples 64

echo "=== SELECTIVE PREDICTION on EXP 5 checkpoint (deep sup, K=1 best) ==="
uv run --no-sync python experiments/selective_prediction.py \
  --cache $CACHE \
  --checkpoint runs/20261226-013457-deepsup-w1.0-s0.1-multihop/ebm.pt \
  --k 1 --eps 0.5 \
  --output runs/selective_pred_deepsup_k1.json

echo "=== SELECTIVE PREDICTION on EXP 4 checkpoint (baseline, K=8 best) ==="
uv run --no-sync python experiments/selective_prediction.py \
  --cache $CACHE \
  --checkpoint runs/20261226-011155-baseline-no-onpolicy-multihop/ebm.pt \
  --k 8 --eps 0.5 \
  --output runs/selective_pred_baseline_k8.json

echo "=== GSM8K cache collection (4k train / 512 eval) ==="
uv run --no-sync python experiments/collect_gsm8k_cache.py \
  --train-samples 4000 --eval-samples 512 \
  --output data/ebm_qwen06b_L22_gsm8k_4k.pt \
  --batch-size 8

echo "=== BATCH 3 DONE ==="