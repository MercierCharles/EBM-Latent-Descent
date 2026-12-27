#!/bin/bash
# Batch 4: Push multi-slot further + diagnostics + Mission B
set -e
cd "$(dirname "$0")/.."
export HIP_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CACHE="data/ebm_qwen06b_L22_multihopD4_8k.pt"

echo "=== EXP 9: Multi-slot M=8, 4000 steps (longer training) ==="
uv run --no-sync python experiments/run_multislot.py \
  --cache $CACHE --num-slots 8 --train-steps 4000 --batch-size 8 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 \
  --unroll-steps 8 --step-size 0.1 \
  --k-grid 0,1,2,4,8,16,30 --eps-grid 0.5,0.8,1.2 \
  --exp-tag multislot-m8-4k

echo "=== EXP 10: Multi-slot M=16, 2000 steps ==="
uv run --no-sync python experiments/run_multislot.py \
  --cache $CACHE --num-slots 16 --train-steps 2000 --batch-size 8 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 \
  --unroll-steps 8 --step-size 0.1 \
  --k-grid 0,1,2,4,8,16 --eps-grid 0.5,0.8,1.2 \
  --exp-tag multislot-m16

echo "=== EXP 11: Multi-slot M=8 + deep sup 0.5, batch=4 (avoid OOM) ==="
uv run --no-sync python experiments/run_multislot.py \
  --cache $CACHE --num-slots 8 --train-steps 2000 --batch-size 4 \
  --w-coda-ce 1.0 --w-dsm 0.5 --w-contrastive 0.2 \
  --w-deep-supervision 0.5 \
  --unroll-steps 8 --step-size 0.1 \
  --k-grid 0,1,2,4,8,16 --eps-grid 0.5,0.8,1.2 \
  --exp-tag multislot-m8-deepsup0.5

echo "=== EXP 12: Multi-slot M=8 + high DSM w=2.0 ==="
uv run --no-sync python experiments/run_multislot.py \
  --cache $CACHE --num-slots 8 --train-steps 2000 --batch-size 8 \
  --w-coda-ce 1.0 --w-dsm 2.0 --w-contrastive 0.2 \
  --unroll-steps 8 --step-size 0.1 \
  --k-grid 0,1,2,4,8,16 --eps-grid 0.5,0.8,1.2 \
  --exp-tag multislot-m8-dsm2.0

echo "=== SELECTIVE PREDICTION on multi-slot M=8 checkpoint ==="
uv run --no-sync python experiments/selective_prediction.py \
  --cache $CACHE \
  --checkpoint runs/20261226-020625-multislot-m8-nods-multihop/ebm_multislot.pt \
  --k 16 --eps 0.8 \
  --output runs/selective_pred_multislot_m8_k16.json 2>&1 || echo "SKIP: multislot checkpoint format not compatible with selective_prediction.py"

echo "=== SELECTIVE PREDICTION on EXP 5 checkpoint (deep sup, K=1) ==="
uv run --no-sync python experiments/selective_prediction.py \
  --cache $CACHE \
  --checkpoint runs/20261226-013457-deepsup-w1.0-s0.1-multihop/ebm.pt \
  --k 1 --eps 0.5 \
  --output runs/selective_pred_deepsup_k1.json 2>&1 || echo "SKIP"

echo "=== GSM8K cache collection (4k train / 512 eval) ==="
uv run --no-sync python experiments/collect_gsm8k_cache.py \
  --train-samples 4000 --eval-samples 512 \
  --output data/ebm_qwen06b_L22_gsm8k_4k.pt \
  --batch-size 8 2>&1 || echo "GSM8K collection failed"

echo "=== BATCH 4 DONE ==="