"""Honest Head-to-Head Benchmark: Greedy (K=0) vs B0 LoRA (Coda) vs LoRA Pretrained EBM.

Evaluates on the exact same cached ARC-Challenge splits (1,417 train+val / 1,172 test) for
both Qwen3-0.6B and Qwen3-1.7B with matched training budget (300 steps), reporting:
  - Fair 4-way {A, B, C, D} Accuracy & Cross-Entropy
  - Calibration (ECE) & Selective Prediction Error-Detection AUROC
  - Trainable parameter count & inference latency
  - Cross-task forgetting check: ARC-adapted B0 LoRA evaluated on untouched multihop D=4!
"""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import compute_ece, save_run_metrics
from latent_posttrain.methods.ebm_pretrained import PretrainedEnergyModule, _inject_lora
from latent_posttrain.pipelines.common import decode_from_core_seq
from latent_posttrain.pipelines.flow_distill import pick_device


def _error_auroc(scores: list[float], correct: list[int], *, higher_means_error: bool) -> float:
    errors = [s for s, c in zip(scores, correct, strict=True) if c == 0]
    corrects = [s for s, c in zip(scores, correct, strict=True) if c == 1]
    if not errors or not corrects:
        return 0.5
    wins = 0.0
    for es in errors:
        for cs in corrects:
            if higher_means_error:
                wins += 1.0 if es > cs else (0.5 if es == cs else 0.0)
            else:
                wins += 1.0 if es < cs else (0.5 if es == cs else 0.0)
    return wins / (len(errors) * len(corrects))


class B0LoRACoda(nn.Module):
    """Standard B0 LoRA baseline directly adapting Coda layers (T=1, no energy/descent)."""

    def __init__(self, backbone: SplitBackbone, *, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.coda = copy.deepcopy(backbone.coda)
        self.final_norm = copy.deepcopy(backbone.final_norm)
        _inject_lora(self.coda, rank=rank, alpha=alpha)
        for p in self.final_norm.parameters():
            p.requires_grad_(True)

    def forward_logits(
        self,
        backbone: SplitBackbone,
        h_seq: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = h_seq.to(dtype=next(self.coda.parameters()).dtype)
        kwargs = backbone._hf_layer_kwargs(x, attention_mask=attention_mask)
        for layer in self.coda:
            out = layer(x, **kwargs)
            x = out[0] if isinstance(out, tuple) else out
        h = self.final_norm(x[:, -1, :])
        return backbone.lm_head(h)


def train_b0_lora(
    model: B0LoRACoda,
    backbone: SplitBackbone,
    train_data: dict[str, Any],
    *,
    device: torch.device,
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 2e-4,
) -> dict[str, float]:
    n = int(train_data["h0"].shape[0])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup = max(1, min(30, steps // 10))

    def _lr_mult(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        prog = (s - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    model.train()
    t0 = time.perf_counter()
    last_ce = 0.0
    for step_i in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        h_seq_b = train_data["h_seq"][idx].to(device)
        mask_b = train_data["ctx_mask"][idx].to(device)
        tgt_b = train_data["target_ids"][idx].to(device)

        logits = model.forward_logits(backbone, h_seq_b, attention_mask=mask_b).float()
        loss = F.cross_entropy(logits, tgt_b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        last_ce = float(loss.detach())
        if (step_i + 1) % max(60, steps // 5) == 0 or step_i + 1 == steps:
            dt = time.perf_counter() - t0
            print(f"  [B0-LoRA {step_i + 1:3d}/{steps} {dt:4.1f}s] ce={last_ce:.4f}")
    return {"train_sec": round(time.perf_counter() - t0, 2), "final_ce": round(last_ce, 4)}


@torch.no_grad()
def eval_4way_arc(
    logits_fn: Any,
    eval_data: dict[str, Any],
    choice_ids: list[int],
    *,
    device: torch.device,
    batch_size: int = 32,
) -> dict[str, float]:
    n = int(eval_data["h0"].shape[0])
    choice_t = torch.tensor(choice_ids, device=device)
    id2idx = {cid: i for i, cid in enumerate(choice_ids)}
    ev_cls = torch.tensor([id2idx[int(t)] for t in eval_data["target_ids"]], dtype=torch.long)

    t0 = time.perf_counter()
    confs_4: list[float] = []
    corrs_4: list[int] = []
    ces_4: list[float] = []
    corrs_full: list[int] = []

    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        lg = logits_fn(s, e).float()
        tgt_b = eval_data["target_ids"][s:e].to(device)
        cls_b = ev_cls[s:e].to(device)

        corrs_full.extend((lg.argmax(-1) == tgt_b).to(torch.int64).cpu().tolist())
        lg4 = lg[:, choice_t]
        ce4 = F.cross_entropy(lg4, cls_b, reduction="none")
        cf4, pr4 = torch.softmax(lg4, dim=-1).max(dim=-1)
        confs_4.extend(cf4.cpu().tolist())
        corrs_4.extend((pr4 == cls_b).to(torch.int64).cpu().tolist())
        ces_4.extend(ce4.cpu().tolist())

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "acc_4way": round(sum(corrs_4) / n, 4),
        "ce_4way": round(sum(ces_4) / n, 4),
        "ece_4way": round(compute_ece(confs_4, corrs_4), 4),
        "auroc_4way": round(_error_auroc(confs_4, corrs_4, higher_means_error=False), 4),
        "acc_full_vocab": round(sum(corrs_full) / n, 4),
        "latency_ms": round(dt_ms, 1),
    }


@torch.no_grad()
def eval_multihop_forgetting(
    backbone: SplitBackbone,
    b0_lora: B0LoRACoda,
    mh_eval: dict[str, Any],
    *,
    device: torch.device,
) -> dict[str, float]:
    """Measure cross-task forgetting: how much ARC B0-LoRA degrades untouched multihop D=4."""
    n = int(mh_eval["h0"].shape[0])
    corr_base, corr_lora = 0, 0
    ce_base, ce_lora = 0.0, 0.0
    for s in range(0, n, 32):
        e = min(s + 32, n)
        h_seq_b = mh_eval["h_seq"][s:e].to(device)
        mask_b = mh_eval["ctx_mask"][s:e].to(device)
        tgt_b = mh_eval["target_ids"][s:e].to(device)
        lg_base = backbone.run_coda(h_seq_b, attention_mask=mask_b)[:, -1, :].float()
        lg_lora = b0_lora.forward_logits(backbone, h_seq_b, attention_mask=mask_b).float()
        corr_base += int((lg_base.argmax(-1) == tgt_b).sum())
        corr_lora += int((lg_lora.argmax(-1) == tgt_b).sum())
        ce_base += float(F.cross_entropy(lg_base, tgt_b, reduction="sum"))
        ce_lora += float(F.cross_entropy(lg_lora, tgt_b, reduction="sum"))
    return {
        "frozen_base_multihop_acc": round(corr_base / n, 4),
        "frozen_base_multihop_ce": round(ce_base / n, 4),
        "arc_b0_lora_multihop_acc": round(corr_lora / n, 4),
        "arc_b0_lora_multihop_ce": round(ce_lora / n, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Honest B0 LoRA vs LoRA Pretrained EBM benchmark")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--arc-cache", default="data/ebm_qwen06b_L22_arc_challenge.pt")
    parser.add_argument("--ebm-ckpt", required=True)
    parser.add_argument("--multihop-cache", default=None)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-lora-ckpt", default=None)
    parser.add_argument("--exp-tag", default="b0-vs-ebm-arc")
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    b_cfg = BackboneConfig(
        name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True
    )
    bb = SplitBackbone.from_config(b_cfg, device=device)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in ["A", "B", "C", "D"]]

    cached = torch.load(args.arc_cache, weights_only=False)
    tr_data, ev_data = cached["train"], cached["eval"]
    ev_bs = 16 if "1.7B" in args.backbone else 32

    # 1. Greedy K=0 (100% frozen baseline)
    res_greedy = eval_4way_arc(
        lambda s, e: decode_from_core_seq(
            bb,
            ev_data["h_seq"][s:e].to(device),
            ev_data["h0"][s:e].to(device),
            attention_mask=ev_data["ctx_mask"][s:e].to(device),
        ),
        ev_data,
        choice_ids,
        device=device,
        batch_size=ev_bs,
    )

    # 2. Train & evaluate B0 LoRA directly on Coda (T=1, no EBM)
    b0_lora = B0LoRACoda(bb, rank=args.lora_rank, alpha=float(args.lora_rank * 2)).to(
        device=device, dtype=torch.bfloat16
    )
    b0_trainable = sum(p.numel() for p in b0_lora.parameters() if p.requires_grad)
    print(
        f"[B0-LoRA] backbone={args.backbone} rank={args.lora_rank} "
        f"trainable={b0_trainable / 1e6:.2f}M"
    )
    b0_tr = train_b0_lora(
        b0_lora,
        bb,
        tr_data,
        device=device,
        steps=args.steps,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    b0_lora.eval()
    res_b0 = eval_4way_arc(
        lambda s, e: b0_lora.forward_logits(
            bb, ev_data["h_seq"][s:e].to(device), attention_mask=ev_data["ctx_mask"][s:e].to(device)
        ),
        ev_data,
        choice_ids,
        device=device,
        batch_size=ev_bs,
    )
    if args.save_lora_ckpt:
        Path(args.save_lora_ckpt).parent.mkdir(parents=True, exist_ok=True)
        torch.save(b0_lora.state_dict(), args.save_lora_ckpt)

    # 3. Evaluate LoRA Pretrained EBM (loaded from exact matched-budget checkpoint)
    m_cfg = MethodConfig(
        name="ebm",
        steps=8,
        ebm_d_model=512,
        ebm_score_layers=2,
        ebm_dropout=0.1,
        ebm_step_size=0.25,
    )
    ebm = PretrainedEnergyModule(
        bb, m_cfg, num_ctx_layers=4, xattn_gamma=1.0, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    ebm.load_state_dict(torch.load(args.ebm_ckpt, weights_only=True, map_location=device))
    ebm.eval()
    ebm_trainable = sum(p.numel() for p in ebm.parameters() if p.requires_grad)

    ebm_results: dict[str, dict[str, float]] = {}
    for k in [1, 2, 4, 8]:
        def _ebm_logits(s: int, e: int, kk: int = k) -> torch.Tensor:
            ctx_b = ev_data["ctx_seq"][s:e].to(device)
            mask_b = ev_data["ctx_mask"][s:e].to(device)
            h0_b = ev_data["h0"][s:e].to(device)
            h_seq_b = ev_data["h_seq"][s:e].to(device)
            mem = ebm.encode_context(bb, ctx_b, ctx_mask=mask_b)
            hk, _ = ebm.refine_from_mem(
                mem,
                h0_b,
                steps=kk,
                step_size=0.25,
                epsilon=0.80,
                relative_eps=True,
                ctx_mask=mask_b,
            )
            return decode_from_core_seq(bb, h_seq_b, hk, attention_mask=mask_b)

        ebm_results[f"K={k}"] = eval_4way_arc(
            _ebm_logits, ev_data, choice_ids, device=device, batch_size=ev_bs
        )

    # 4. Cross-task forgetting check (if multihop cache provided)
    forgetting: dict[str, float] | None = None
    if args.multihop_cache and Path(args.multihop_cache).exists():
        mh_eval = torch.load(args.multihop_cache, weights_only=False)["eval"]
        forgetting = eval_multihop_forgetting(bb, b0_lora, mh_eval, device=device)

    print(f"\n=== HONEST HEAD-TO-HEAD: {args.backbone} on ARC-Challenge (N=1172) ===")
    print(f"  Greedy (K=0, 0M params)         | {res_greedy}")
    print(f"  B0 LoRA Coda ({b0_trainable / 1e6:.2f}M, T=1)     | {res_b0}")
    for k_lbl, row in ebm_results.items():
        print(f"  LoRA EBM ({ebm_trainable / 1e6:.2f}M, {k_lbl:3s})       | {row}")
    if forgetting:
        print(f"  Cross-task forgetting (multihop)| {forgetting}")

    out = save_run_metrics(
        args.output_dir,
        args.exp_tag,
        {
            "backbone": args.backbone,
            "greedy": res_greedy,
            "b0_lora": {"trainable_params": b0_trainable, "train": b0_tr, "eval": res_b0},
            "lora_ebm": {"trainable_params": ebm_trainable, "eval": ebm_results},
            "cross_task_forgetting": forgetting,
        },
    )
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
