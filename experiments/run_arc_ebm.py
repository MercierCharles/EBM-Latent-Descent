"""Real-world ARC-Challenge (A/B/C/D) benchmark for LoRA PretrainedEnergyModule.

Tests Energy-Based Latent Descent on natural-language science reasoning (single exact
choice token A/B/C/D, zero CoT) with lightweight LoRA on cloned pretrained layers to
prevent overfitting on the 1,119-sample ARC-Challenge training split.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from run_pretrained_ebm import evaluate_full, train_stage
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.ebm_pretrained import PretrainedEnergyModule
from latent_posttrain.pipelines.common import TaskSample
from latent_posttrain.pipelines.ebm_descent import collect_ebm_pairs
from latent_posttrain.pipelines.flow_distill import pick_device

_LABEL_MAP = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}


def _format_arc_samples(split: str, limit: int | None = None) -> list[TaskSample]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split=split)
    samples: list[TaskSample] = []
    for row in ds:
        raw_labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans = _LABEL_MAP.get(str(row["answerKey"]).strip(), str(row["answerKey"]).strip())
        labels = [_LABEL_MAP.get(str(lb).strip(), str(lb).strip()) for lb in raw_labels]
        if ans not in ("A", "B", "C", "D") or ans not in labels:
            continue
        choice_lines = "\n".join(
            f"{lb}. {tx}" for lb, tx in zip(labels, texts, strict=True)
        )
        prompt = (
            f"Question: {row['question']}\n"
            f"{choice_lines}\n"
            "Respond with only the letter of the correct answer (A, B, C, or D).\nAnswer:"
        )
        samples.append(
            TaskSample(
                direct_prompt=prompt,
                cot_prompt=prompt,
                wrong_cot_prompt=prompt,
                answer=ans,
            )
        )
        if limit is not None and len(samples) >= limit:
            break
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="LoRA Pretrained EBM on ARC-Challenge")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--num-ctx-layers", type=int, default=4)
    parser.add_argument("--use-lora", action="store_true", default=True)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--train-steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ctx-lr", type=float, default=2e-4)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--unroll-steps", type=int, default=6)
    parser.add_argument("--step-size", type=float, default=0.25)
    parser.add_argument("--eps-rel", type=float, default=1.0)
    parser.add_argument("--cache-path", default="data/ebm_qwen06b_L22_arc_challenge.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="lora-ebm-arc-challenge")
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    b_cfg = BackboneConfig(
        name=args.backbone,
        prelude_layers=args.prelude_layers,
        core_layers=args.core_layers,
        freeze_backbone=True,
    )
    backbone = SplitBackbone.from_config(b_cfg, device=device)

    cache_p = Path(args.cache_path)
    if cache_p.exists():
        print(f"[cache] loading {cache_p}")
        cached: dict[str, Any] = torch.load(cache_p, weights_only=False)
        train_data, eval_data = cached["train"], cached["eval"]
    else:
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.backbone)
        tr_s = _format_arc_samples("train") + _format_arc_samples("validation")
        ev_s = _format_arc_samples("test")
        print(f"[arc] collecting {len(tr_s)} train+val / {len(ev_s)} test...")
        train_data = collect_ebm_pairs(
            backbone,
            tokenizer,
            tr_s,
            max_len=256,
            device=device,
            batch_size=32,
            ctx_source="core",
            keep_h_seq=True,
            direct_only=True,
        )
        eval_data = collect_ebm_pairs(
            backbone,
            tokenizer,
            ev_s,
            max_len=256,
            device=device,
            batch_size=32,
            ctx_source="core",
            keep_h_seq=True,
            direct_only=True,
        )
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"train": train_data, "eval": eval_data}, cache_p)
        print(f"[arc] saved {cache_p} in {time.perf_counter() - t0:.1f}s")

    m_cfg = MethodConfig(
        name="ebm",
        steps=args.unroll_steps,
        ebm_d_model=512,
        ebm_score_layers=2,
        ebm_dropout=0.1,
        ebm_step_size=args.step_size,
        ebm_epsilon=args.eps_rel,
    )
    ebm = PretrainedEnergyModule(
        backbone,
        m_cfg,
        num_ctx_layers=args.num_ctx_layers,
        xattn_gamma=1.0,
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    ebm.set_latent_scale(train_data["h0"])

    n_total = sum(p.numel() for p in ebm.parameters())
    n_train = sum(p.numel() for p in ebm.parameters() if p.requires_grad)
    print(
        f"[arc-ebm] backbone={args.backbone} trainable={n_train / 1e6:.2f}M / {n_total / 1e6:.2f}M "
        f"train={train_data['h0'].shape[0]} test={eval_data['h0'].shape[0]}"
    )

    tr_stats = train_stage(
        ebm,
        backbone,
        train_data,
        device=device,
        steps=args.train_steps,
        batch_size=args.batch_size,
        ctx_lr=args.ctx_lr,
        head_lr=args.head_lr,
        w_coda_ce=1.0,
        w_dsm=0.0,
        w_contrastive=0.0,
        contrastive_beta=16.0,
        unroll_steps=args.unroll_steps,
        step_size=args.step_size,
        eps_rel=args.eps_rel,
        stage_label="ARC",
        log_every=max(50, args.train_steps // 5),
    )

    eval_res = evaluate_full(
        backbone,
        ebm,
        eval_data,
        device=device,
        k_grid=[0, 1, 2, 4, 8, 16],
        eps_grid=[0.5, 0.8, 1.2],
        step_size=args.step_size,
        rerank_n=16,
    )
    print(f"\n=== ARC-Challenge Results ({args.exp_tag}) ===")
    for row in eval_res["descent"]:
        print(
            f"  {row['mode']:11s} K={row['K']:2d} eps={row['eps_rel']:.2f} | "
            f"acc={row['acc']:.4f} ce={row['ce']:.4f} ece={row['ece']:.4f} "
            f"drop={row['mean_energy_drop']:.4f} ({row['latency_ms']:.1f}ms)"
        )
    rr = eval_res["rerank"]
    print(
        f"  {rr['mode']:11s} N={rr['N']:2d}          | "
        f"acc={rr['acc']:.4f} ce={rr['ce']:.4f} ece={rr['ece']:.4f} ({rr['latency_ms']:.1f}ms)"
    )
    print(f"  selective_prediction={eval_res['selective_prediction']}")

    out = save_run_metrics(
        args.output_dir,
        f"{args.exp_tag}-arc",
        {
            "pipeline": "lora_pretrained_ebm_arc",
            "backbone": args.backbone,
            "trainable_params": n_train,
            "total_params": n_total,
            "hparams": vars(args),
            "train_stats": tr_stats,
            "eval": eval_res,
        },
    )
    torch.save(ebm.state_dict(), out.parent / "ebm_pretrained.pt")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
