"""Collect EBM pairs cache for GSM8K (direct + CoT + wrong-CoT).

Usage:
    HIP_VISIBLE_DEVICES=0 uv run --no-sync python experiments/collect_gsm8k_cache.py \
        --train-samples 4000 --eval-samples 512 \
        --output data/ebm_qwen06b_L22_gsm8k_4k.pt
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig
from latent_posttrain.pipelines.common import build_task_samples
from latent_posttrain.pipelines.ebm_descent import collect_ebm_pairs
from latent_posttrain.pipelines.flow_distill import pick_device


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--train-samples", type=int, default=4000)
    parser.add_argument("--eval-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--output", required=True)
    parser.add_argument("--direct-only", action="store_true")
    args = parser.parse_args()

    device = pick_device()
    print(f"device={device}")

    b_cfg = BackboneConfig(
        name=args.backbone,
        prelude_layers=args.prelude_layers,
        core_layers=args.core_layers,
        freeze_backbone=True,
    )
    backbone = SplitBackbone.from_config(b_cfg, device=device)

    tokenizer = None
    if not backbone.is_tiny:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(b_cfg.name)

    print(f"Building {args.train_samples} train / {args.eval_samples} eval GSM8K samples...")
    train_samples = build_task_samples(
        "gsm8k", args.train_samples, seed=args.seed, split="train"
    )
    eval_samples = build_task_samples(
        "gsm8k", args.eval_samples, seed=args.seed + 1000, split="test"
    )

    t0 = time.perf_counter()
    print("Collecting train pairs...")
    train_data = collect_ebm_pairs(
        backbone,
        tokenizer,
        train_samples,
        max_len=args.max_len,
        device=device,
        batch_size=args.batch_size,
        ctx_source="core",
        keep_h_seq=True,
        direct_only=args.direct_only,
    )
    print(f"  train collected in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    print("Collecting eval pairs...")
    eval_data = collect_ebm_pairs(
        backbone,
        tokenizer,
        eval_samples,
        max_len=args.max_len,
        device=device,
        batch_size=args.batch_size,
        ctx_source="core",
        keep_h_seq=True,
        direct_only=False,
    )
    print(f"  eval collected in {time.perf_counter() - t0:.1f}s")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": train_data, "eval": eval_data}, output_path)
    print(f"Saved -> {output_path}")
    print(f"  train ctx_seq: {train_data['ctx_seq'].shape}")
    print(f"  eval ctx_seq: {eval_data['ctx_seq'].shape}")


if __name__ == "__main__":
    main()
