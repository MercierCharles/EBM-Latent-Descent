"""Evaluate Adaptive EBM -> CoT Routing Pareto Curve (Accuracy vs Avg Output Tokens).

Compares routing low-confidence problems to full CoT using:
1. Frozen Greedy confidence (baseline)
2. EBM Latent Descent (K steps) confidence

Usage:
    HIP_VISIBLE_DEVICES=0 uv run --no-sync python experiments/eval_adaptive_routing.py \
        --checkpoint runs/20261226-094927-pretrained-ebm-replay-4v-L4-multihop/ebm_pretrained.pt \
        --k 4 --eps 0.80
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.methods.ebm_pretrained import PretrainedEnergyModule
from latent_posttrain.pipelines.common import build_task_samples, decode_from_core_seq
from latent_posttrain.pipelines.flow_distill import pick_device


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Adaptive EBM -> CoT routing Pareto evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval-cache", default="data/ebm_qwen06b_L22_multihopD4_8k.pt")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--num-ctx-layers", type=int, default=4)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--eps", type=float, default=0.80)
    parser.add_argument("--step-size", type=float, default=0.25)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = pick_device()
    b_cfg = BackboneConfig(
        name=args.backbone,
        prelude_layers=args.prelude_layers,
        core_layers=args.core_layers,
        freeze_backbone=True,
    )
    bb = SplitBackbone.from_config(b_cfg, device=device)
    tok = AutoTokenizer.from_pretrained(args.backbone)

    eval_data = torch.load(args.eval_cache, weights_only=False)["eval"]
    n = int(eval_data["h0"].shape[0])
    samples = build_task_samples("multihop", n, difficulty=4, seed=1042, split="test")
    cot_token_lens = [
        len(tok.encode(s.cot_prompt, add_special_tokens=False))
        - len(tok.encode(s.direct_prompt, add_special_tokens=False))
        for s in samples
    ]
    avg_cot_tokens = sum(cot_token_lens) / max(len(cot_token_lens), 1)

    m_cfg = MethodConfig(
        name="ebm",
        steps=args.k,
        ebm_d_model=512,
        ebm_score_layers=2,
        ebm_dropout=0.05,
        ebm_step_size=args.step_size,
        ebm_epsilon=args.eps,
    )
    ebm = PretrainedEnergyModule(
        bb, m_cfg, num_ctx_layers=args.num_ctx_layers, xattn_gamma=1.0
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    ebm.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location=device))
    ebm.eval()

    k0_confs: list[float] = []
    k0_corrs: list[int] = []
    ebm_confs: list[float] = []
    ebm_corrs: list[int] = []
    cot_corrs: list[int] = []

    for s in range(0, n, 32):
        e = min(s + 32, n)
        ctx_b = eval_data["ctx_seq"][s:e].to(device)
        mask_b = eval_data["ctx_mask"][s:e].to(device)
        h0_b = eval_data["h0"][s:e].to(device)
        hp_b = eval_data["h_pos"][s:e].to(device)
        h_seq_b = eval_data["h_seq"][s:e].to(device)
        tgt_b = eval_data["target_ids"][s:e].to(device)

        mem = ebm.encode_context(bb, ctx_b, ctx_mask=mask_b)
        hk, _ = ebm.refine_from_mem(
            mem,
            h0_b,
            steps=args.k,
            step_size=args.step_size,
            epsilon=args.eps,
            relative_eps=True,
            ctx_mask=mask_b,
        )
        lg0 = decode_from_core_seq(bb, h_seq_b, h0_b, attention_mask=mask_b).float()
        lgk = decode_from_core_seq(bb, h_seq_b, hk, attention_mask=mask_b).float()
        lgp = decode_from_core_seq(bb, h_seq_b, hp_b, attention_mask=mask_b).float()

        c0, pr0 = torch.softmax(lg0, dim=-1).max(dim=-1)
        ck, prk = torch.softmax(lgk, dim=-1).max(dim=-1)
        prp = lgp.argmax(dim=-1)

        k0_confs.extend(c0.cpu().tolist())
        k0_corrs.extend((pr0 == tgt_b).to(torch.int64).cpu().tolist())
        ebm_confs.extend(ck.cpu().tolist())
        ebm_corrs.extend((prk == tgt_b).to(torch.int64).cpu().tolist())
        cot_corrs.extend((prp == tgt_b).to(torch.int64).cpu().tolist())

    order_k0 = sorted(range(n), key=lambda i: k0_confs[i])
    order_ebm = sorted(range(n), key=lambda i: ebm_confs[i])

    print(f"Checkpoint: {args.checkpoint} (K={args.k}, eps={args.eps})")
    print(f"Avg CoT tokens: {avg_cot_tokens:.1f} vs 1 direct token")
    print(
        f"{'CoT Fallback %':>14s} | {'Avg Tokens':>10s} | "
        f"{'Greedy->CoT':>11s} | {'EBM->CoT':>10s} | {'Savings':>8s}"
    )
    print("-" * 66)
    rows = []
    for fb_pct in [0, 10, 20, 30, 35, 40, 50, 60, 75, 100]:
        n_fb = int(round(n * fb_pct / 100.0))
        fb_k0 = set(order_k0[:n_fb])
        fb_ebm = set(order_ebm[:n_fb])
        acc_k0 = sum(cot_corrs[i] if i in fb_k0 else k0_corrs[i] for i in range(n)) / n
        acc_ebm = sum(cot_corrs[i] if i in fb_ebm else ebm_corrs[i] for i in range(n)) / n
        avg_tok = 1.0 + (fb_pct / 100.0) * avg_cot_tokens
        savings = (1.0 - avg_tok / (1.0 + avg_cot_tokens)) * 100.0
        print(
            f"{fb_pct:13d}% | {avg_tok:10.1f} | "
            f"{acc_k0 * 100:10.2f}% | {acc_ebm * 100:9.2f}% | {savings:7.1f}%"
        )
        rows.append(
            {
                "fallback_pct": fb_pct,
                "avg_tokens": round(avg_tok, 1),
                "greedy_route_acc": round(acc_k0, 4),
                "ebm_route_acc": round(acc_ebm, 4),
                "token_savings_pct": round(savings, 1),
            }
        )

    if args.output:
        payload = {
            "checkpoint": args.checkpoint,
            "n": n,
            "avg_cot_tokens": round(avg_cot_tokens, 1),
            "rows": rows,
        }
        Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Saved -> {args.output}")


if __name__ == "__main__":
    main()
