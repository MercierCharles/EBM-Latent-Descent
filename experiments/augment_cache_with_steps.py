"""Augment an existing EBM cache with intermediate CoT step hidden states (h_steps).

Loads an existing cache, reconstructs the same task samples, encodes each sample's
cot_step_prompts, and saves a new cache with the additional `h_steps` tensor.

Usage:
    HIP_VISIBLE_DEVICES=0 uv run --no-sync python experiments/augment_cache_with_steps.py \
        --cache data/ebm_qwen06b_L22_multihopD4_8k.pt \
        --output data/ebm_qwen06b_L22_multihopD4_8k_steps.pt \
        --train-samples 8000 --eval-samples 512 --difficulty 4 --seed 42
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig
from latent_posttrain.pipelines.common import (
    build_task_samples,
    encode_prompts_left_padded,
)
from latent_posttrain.pipelines.flow_distill import pick_device


@torch.no_grad()
def compute_h_steps(
    backbone: SplitBackbone,
    tokenizer: object | None,
    samples: list,
    *,
    max_len: int,
    device: torch.device,
    batch_size: int = 32,
) -> torch.Tensor:
    """Encode cot_step_prompts for all samples -> (N, max_steps, D) hidden states."""
    all_h_steps: list[torch.Tensor] = []
    n = len(samples)
    eff_bs = 1 if backbone.is_tiny else max(1, batch_size)

    for start in range(0, n, eff_bs):
        batch = samples[start : start + eff_bs]
        all_prompts: list[str] = []
        all_answers: list[str] = []
        counts: list[int] = []
        for s in batch:
            prompts = s.cot_step_prompts
            counts.append(len(prompts))
            all_prompts.extend(prompts)
            all_answers.extend([s.answer] * len(prompts))

        if not all_prompts:
            # No step prompts for this batch; pad with zeros.
            hidden_d = backbone.hidden_size
            max_steps = max(counts) if counts else 0
            all_h_steps.append(torch.zeros(len(batch), max_steps, hidden_d))
            continue

        max_steps = max(counts)
        st_ids, st_mask, _ = encode_prompts_left_padded(
            all_prompts,
            all_answers,
            backbone=backbone,
            tokenizer=tokenizer,
            max_len=max_len,
            device=device,
        )
        attn_s = None if backbone.is_tiny else st_mask
        h_st_seq = backbone.run_core(
            backbone.run_prelude(st_ids, attention_mask=attn_s),
            attention_mask=attn_s,
        )
        h_last = h_st_seq[:, -1, :].detach().cpu()  # (total_prefixes, D)

        hidden_d = h_last.shape[-1]
        padded = torch.zeros(len(batch), max_steps, hidden_d, dtype=h_last.dtype)
        offset = 0
        for i, cnt in enumerate(counts):
            if cnt > 0:
                padded[i, :cnt] = h_last[offset : offset + cnt]
                offset += cnt
        all_h_steps.append(padded)

        if (start // eff_bs) % 20 == 0:
            print(f"  [h_steps] {start + len(batch)}/{n}")

    return torch.cat(all_h_steps, dim=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True, help="Input cache path")
    parser.add_argument("--output", required=True, help="Output cache path")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--task", default="multihop")
    parser.add_argument("--difficulty", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=8000)
    parser.add_argument("--eval-samples", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-len", type=int, default=512)
    args = parser.parse_args()

    device = pick_device()
    print(f"device={device}")

    b_cfg = BackboneConfig(
        name=args.backbone,
        prelude_layers=args.prelude_layers,
        core_layers=args.core_layers,
        freeze_backbone=True,
        use_lora=False,
    )
    backbone = SplitBackbone.from_config(b_cfg, device=device)

    tokenizer = None
    if not backbone.is_tiny:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(b_cfg.name)

    # Load existing cache.
    print(f"Loading cache: {args.cache}")
    cached = torch.load(args.cache, weights_only=False)
    train_data, eval_data = cached["train"], cached["eval"]

    # Reconstruct samples with the same seeds used in the original collection.
    train_samples = build_task_samples(
        args.task, args.train_samples, difficulty=args.difficulty, seed=args.seed, split="train"
    )
    eval_samples = build_task_samples(
        args.task,
        args.eval_samples,
        difficulty=args.difficulty,
        seed=args.seed + 1000,
        split="test",
    )

    # Sanity check: verify h0 matches.
    print("Sanity check: verifying h0 alignment...")
    n_check = min(64, len(train_samples))
    check_prompts = [s.direct_prompt for s in train_samples[:n_check]]
    check_answers = [s.answer for s in train_samples[:n_check]]
    d_ids, d_mask, _ = encode_prompts_left_padded(
        check_prompts,
        check_answers,
        backbone=backbone,
        tokenizer=tokenizer,
        max_len=256,
        device=device,
    )
    attn_d = None if backbone.is_tiny else d_mask
    h_check = backbone.run_core(
        backbone.run_prelude(d_ids, attention_mask=attn_d), attention_mask=attn_d
    )[:, -1, :].detach().cpu()
    h0_cached = train_data["h0"][:n_check].cpu()
    max_diff = (h_check.float() - h0_cached.float()).abs().max().item()
    print(f"  max |h0_recomputed - h0_cached| = {max_diff:.6f}")
    if max_diff > 0.1:
        print("  WARNING: h0 mismatch! Seeds or config may differ from original cache.")

    # Compute h_steps for train and eval.
    t0 = time.perf_counter()
    print(f"Computing h_steps for {len(train_samples)} train samples...")
    train_h_steps = compute_h_steps(
        backbone,
        tokenizer,
        train_samples,
        max_len=args.max_len,
        device=device,
        batch_size=args.batch_size,
    )
    print(f"  train h_steps: shape={train_h_steps.shape} ({time.perf_counter() - t0:.1f}s)")

    t0 = time.perf_counter()
    print(f"Computing h_steps for {len(eval_samples)} eval samples...")
    eval_h_steps = compute_h_steps(
        backbone,
        tokenizer,
        eval_samples,
        max_len=args.max_len,
        device=device,
        batch_size=args.batch_size,
    )
    print(f"  eval h_steps: shape={eval_h_steps.shape} ({time.perf_counter() - t0:.1f}s)")

    # Merge into cache.
    train_data["h_steps"] = train_h_steps
    eval_data["h_steps"] = eval_h_steps

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train": train_data, "eval": eval_data}, output_path)
    print(f"Saved augmented cache -> {output_path}")


if __name__ == "__main__":
    main()
