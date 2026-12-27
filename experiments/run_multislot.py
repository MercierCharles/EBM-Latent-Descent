"""Multi-slot latent scratchpad EBM training pipeline.

Trains a MultiSlotEnergyModule (M latent slots with self-attention) on cached
multihop data, then evaluates the K-sweep. Usage:

    HIP_VISIBLE_DEVICES=0 uv run --no-sync python experiments/run_multislot.py \
        --cache data/ebm_qwen06b_L22_multihopD4_8k.pt \
        --num-slots 4 --train-steps 2000 --exp-tag multislot-m4
"""

from __future__ import annotations

import argparse
import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.ebm_slots import MultiSlotEnergyModule
from latent_posttrain.pipelines.common import decode_from_core_seq
from latent_posttrain.pipelines.ebm_descent import (
    _eval_latent_states,
    _extract_ctx_inputs,
)
from latent_posttrain.pipelines.flow_distill import pick_device


def train_multislot(
    ebm: MultiSlotEnergyModule,
    train_data: dict[str, Any],
    eval_data: dict[str, Any],
    *,
    device: torch.device,
    backbone: SplitBackbone,
    steps: int = 2000,
    batch_size: int = 32,
    lr: float = 3e-4,
    w_coda_ce: float = 1.0,
    w_dsm: float = 0.5,
    w_contrastive: float = 0.2,
    w_deep_supervision: float = 0.0,
    unroll_steps: int = 8,
    step_size: float = 0.1,
    eps_rel: float = 0.8,
    log_every: int = 200,
) -> dict[str, float]:
    """Train multi-slot EBM with unrolled CE + DSM + contrastive + deep supervision."""
    rms_scale = ebm.set_latent_scale(train_data["h0"])

    ctx_bytes = train_data["ctx_seq"].numel() * train_data["ctx_seq"].element_size()
    resident_gpu = device.type == "cuda" and ctx_bytes < 2 * 1024**3
    tr: dict[str, Any] = {}
    for k, v in train_data.items():
        if isinstance(v, torch.Tensor) and resident_gpu:
            tr[k] = v.to(device)
        else:
            tr[k] = v

    n = int(tr["h0"].shape[0])
    bs = min(batch_size, n)
    idx_dev = device if resident_gpu else torch.device("cpu")

    ebm.train()
    opt = torch.optim.AdamW(ebm.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(1, min(40, steps // 10))

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)

    last_ce = 0.0
    last_ds = 0.0
    has_cot = "h_pos" in tr and "h_neg" in tr

    for step_idx in range(steps):
        idx = torch.randint(0, n, (bs,), device=idx_dev)
        ctx_b, mask_b = _extract_ctx_inputs(tr, idx, ctx_mode="core", device=device)
        h0_b = tr["h0"][idx].to(device)
        hp_b = tr["h_pos"][idx].to(device) if has_cot else None
        hn_b = tr["h_neg"][idx].to(device) if has_cot else None

        ctx_mem, ctx_pool = ebm.encode_context(ctx_b, ctx_mask=mask_b)
        total_loss = h0_b.new_zeros((), dtype=torch.float32)

        # 1. Contrastive: E(h_pos) < E(h_neg), E(h_pos) < E(h0)
        if w_contrastive > 0.0 and hp_b is not None and hn_b is not None:
            slots_pos = ebm.init_slots(hp_b)
            slots_neg = ebm.init_slots(hn_b)
            slots_h0 = ebm.init_slots(h0_b)
            e_pos = ebm.energy_slots(ctx_mem, ctx_pool, slots_pos, ctx_mask=mask_b)
            e_neg = ebm.energy_slots(ctx_mem, ctx_pool, slots_neg, ctx_mask=mask_b)
            e_h0 = ebm.energy_slots(ctx_mem, ctx_pool, slots_h0, ctx_mask=mask_b)
            margin = F.softplus(16.0 * (e_pos - e_neg) + 1.0).mean()
            margin += F.softplus(16.0 * (e_pos - e_h0) + 1.0).mean()
            total_loss = total_loss + w_contrastive * margin

        # 2. DSM: train gradient field to point from h0 towards h_pos (slot-wise).
        if w_dsm > 0.0 and hp_b is not None:
            param_dtype = ebm.slot_in.weight.dtype
            scale = ebm.h_rms_scale.to(dtype=param_dtype, device=h0_b.device)
            slots_0 = ebm.init_slots(h0_b).detach().to(param_dtype) / scale
            slots_p = ebm.init_slots(hp_b).detach().to(param_dtype) / scale
            t = torch.rand((bs, 1, 1), device=device, dtype=param_dtype)
            noise = torch.randn_like(slots_p) * 0.15
            slots_t = ((1.0 - t) * slots_p + t * slots_0 + noise).detach().requires_grad_(True)
            e_t = ebm.energy_slots(ctx_mem, ctx_pool, slots_t * scale, ctx_mask=mask_b)
            (grad_u,) = torch.autograd.grad(e_t.sum(), slots_t, create_graph=True)
            score = -float(ebm.hidden_size) * grad_u
            target = slots_p - slots_t.detach()
            dsm_loss = F.mse_loss(score, target)
            total_loss = total_loss + w_dsm * dsm_loss
            last_ds = float(dsm_loss.detach())

        # 3. Unrolled descent + Coda CE (+ deep supervision).
        if w_coda_ce > 0.0 or w_deep_supervision > 0.0:
            k_unroll = int(torch.randint(2, unroll_steps + 1, (1,)).item())
            need_intermediate = w_deep_supervision > 0.0
            if need_intermediate:
                h_k, _, h_intermediate = ebm.refine_slots(
                    ctx_mem,
                    ctx_pool,
                    h0_b,
                    steps=k_unroll,
                    step_size=step_size,
                    epsilon=eps_rel,
                    relative_eps=True,
                    ctx_mask=mask_b,
                    create_graph=True,
                    return_intermediate=True,
                )
            else:
                h_k, _ = ebm.refine_slots(
                    ctx_mem,
                    ctx_pool,
                    h0_b,
                    steps=k_unroll,
                    step_size=step_size,
                    epsilon=eps_rel,
                    relative_eps=True,
                    ctx_mask=mask_b,
                    create_graph=True,
                )
                h_intermediate = None

            h_seq_b = tr["h_seq"][idx].to(device)
            tgt_b = tr["target_ids"][idx].to(device)
            attn_b = None if backbone.is_tiny else tr["ctx_mask"][idx].to(device)

            if w_coda_ce > 0.0:
                logits = decode_from_core_seq(backbone, h_seq_b, h_k, attention_mask=attn_b)
                ce_loss = F.cross_entropy(logits.float(), tgt_b)
                total_loss = total_loss + w_coda_ce * ce_loss
                last_ce = float(ce_loss.detach())

            if w_deep_supervision > 0.0 and h_intermediate is not None:
                # h_intermediate: (k_unroll, B, M, D) — aggregate each step's slots.
                ds_loss = h0_b.new_zeros((), dtype=torch.float32)
                for k in range(k_unroll):
                    slots_k = h_intermediate[k]  # (B, M, D)
                    agg_k = ebm.aggregate_slots(ctx_mem, ctx_pool, slots_k, ctx_mask=mask_b)
                    logits_k = decode_from_core_seq(
                        backbone, h_seq_b, agg_k, attention_mask=attn_b
                    )
                    ce_k = F.cross_entropy(logits_k.float(), tgt_b)
                    ds_loss = ds_loss + ce_k
                ds_loss = ds_loss / k_unroll
                total_loss = total_loss + w_deep_supervision * ds_loss
                last_ds = float(ds_loss.detach())

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(ebm.parameters(), 1.0)
        opt.step()
        sched.step()

        if log_every > 0 and ((step_idx + 1) % log_every == 0 or step_idx + 1 == steps):
            print(
                f"  [step {step_idx + 1:4d}/{steps}] loss={float(total_loss.detach()):.4f} "
                f"ce={last_ce:.4f} dsm={last_ds:.4f}"
            )

    return {
        "h_rms_scale": round(rms_scale, 4),
        "final_ce": round(last_ce, 5),
        "final_dsm": round(last_ds, 5),
    }


@torch.no_grad()
def eval_multislot(
    backbone: SplitBackbone,
    ebm: MultiSlotEnergyModule,
    eval_data: dict[str, Any],
    *,
    device: torch.device,
    k_grid: list[int],
    eps_grid: list[float],
    step_size: float,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate multi-slot EBM across K and eps grids."""
    ebm.eval()
    n = int(eval_data["h0"].shape[0])
    eff_bs = min(batch_size, n)

    # Geometry.
    h0_f = eval_data["h0"].float()
    hp_f = eval_data["h_pos"].float()
    ora_acc, ora_ce, _ = _eval_latent_states(
        backbone, eval_data, eval_data["h_pos"], device=device, batch_size=eff_bs
    )
    geometry = {
        "mean_h0_norm": round(float(h0_f.norm(dim=-1).mean()), 2),
        "oracle_hpos_inj_acc": round(ora_acc, 4),
        "oracle_hpos_inj_ce": round(ora_ce, 4),
    }

    # Precompute context memories.
    ctx_mems: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    for start in range(0, n, eff_bs):
        idx = torch.arange(start, min(start + eff_bs, n))
        ctx_b, mask_b = _extract_ctx_inputs(eval_data, idx, ctx_mode="core", device=device)
        mem_b, pool_b = ebm.encode_context(ctx_b, ctx_mask=mask_b)
        ctx_mems.append((mem_b, pool_b, mask_b))

    rows: list[dict[str, Any]] = []
    for k in k_grid:
        eps_values = [0.0] if k == 0 else eps_grid
        for eps in eps_values:
            t0 = time.perf_counter()
            refined_chunks: list[torch.Tensor] = []
            for b_idx, start in enumerate(range(0, n, eff_bs)):
                end = min(start + eff_bs, n)
                h0_b = eval_data["h0"][start:end].to(device)
                if k == 0:
                    # K=0: aggregate initial slots.
                    mem_b, pool_b, mask_b = ctx_mems[b_idx]
                    slots = ebm.init_slots(h0_b)
                    agg = ebm.aggregate_slots(mem_b, pool_b, slots, ctx_mask=mask_b)
                    refined_chunks.append(agg.cpu())
                else:
                    mem_b, pool_b, mask_b = ctx_mems[b_idx]
                    agg, _ = ebm.refine_slots(
                        mem_b,
                        pool_b,
                        h0_b,
                        steps=k,
                        step_size=step_size,
                        epsilon=eps,
                        relative_eps=True,
                        ctx_mask=mask_b,
                        create_graph=False,
                    )
                    refined_chunks.append(agg.cpu())
            h_all = torch.cat(refined_chunks, dim=0)
            acc, ce, ece = _eval_latent_states(
                backbone, eval_data, h_all, device=device, batch_size=eff_bs
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            cos_hpos = float(F.cosine_similarity(h_all.float(), hp_f, dim=-1).mean())
            rows.append(
                {
                    "K": k,
                    "eps_rel": eps,
                    "acc": round(acc, 4),
                    "ce": round(ce, 4),
                    "ece": round(ece, 4),
                    "cos_hpos": round(cos_hpos, 4),
                    "latency_ms": round(dt_ms, 2),
                }
            )

    return {"geometry": geometry, "descent": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", required=True)
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--num-slots", type=int, default=4)
    parser.add_argument("--train-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--w-coda-ce", type=float, default=1.0)
    parser.add_argument("--w-dsm", type=float, default=0.5)
    parser.add_argument("--w-contrastive", type=float, default=0.2)
    parser.add_argument("--w-deep-supervision", type=float, default=0.0)
    parser.add_argument("--unroll-steps", type=int, default=8)
    parser.add_argument("--step-size", type=float, default=0.1)
    parser.add_argument("--eps-rel", type=float, default=0.8)
    parser.add_argument("--ebm-d-model", type=int, default=512)
    parser.add_argument("--k-grid", default="0,1,2,4,8,16")
    parser.add_argument("--eps-grid", default="0.5,0.8,1.2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="multislot")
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

    cached = torch.load(args.cache, weights_only=False)
    train_data, eval_data = cached["train"], cached["eval"]

    m_cfg = MethodConfig(name="ebm", steps=10)
    m_cfg.ebm_d_model = args.ebm_d_model
    m_cfg.ebm_step_size = args.step_size
    m_cfg.ebm_epsilon = args.eps_rel

    ebm = MultiSlotEnergyModule(
        backbone.hidden_size, m_cfg, num_slots=args.num_slots
    ).to(device=device, dtype=torch.float32)
    n_params = sum(p.numel() for p in ebm.parameters())
    print(f"MultiSlot EBM: {n_params / 1e6:.2f}M params, M={args.num_slots} slots")

    t0 = time.perf_counter()
    train_stats = train_multislot(
        ebm,
        train_data,
        eval_data,
        device=device,
        backbone=backbone,
        steps=args.train_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        w_coda_ce=args.w_coda_ce,
        w_dsm=args.w_dsm,
        w_contrastive=args.w_contrastive,
        w_deep_supervision=args.w_deep_supervision,
        unroll_steps=args.unroll_steps,
        step_size=args.step_size,
        eps_rel=args.eps_rel,
    )
    train_stats["train_sec"] = round(time.perf_counter() - t0, 2)
    train_stats["ebm_params"] = n_params

    k_grid = [int(s) for s in args.k_grid.split(",") if s]
    eps_grid = [float(s) for s in args.eps_grid.split(",") if s]
    eval_res = eval_multislot(
        backbone,
        ebm,
        eval_data,
        device=device,
        k_grid=k_grid,
        eps_grid=eps_grid,
        step_size=args.step_size,
    )

    print(f"\n=== MultiSlot M={args.num_slots} Results ===")
    print(f"geometry={eval_res['geometry']}")
    print(f"train={train_stats}")
    for row in eval_res["descent"]:
        print(
            f"  K={row['K']:2d} eps={row['eps_rel']:.2f} | "
            f"acc={row['acc']:.4f} ce={row['ce']:.4f} ece={row['ece']:.4f} "
            f"cos={row['cos_hpos']:.4f} ({row['latency_ms']:.1f}ms)"
        )

    out = save_run_metrics(
        args.output_dir,
        f"{args.exp_tag}-multihop",
        {
            "pipeline": "multislot_ebm",
            "backbone": args.backbone,
            "num_slots": args.num_slots,
            "seed": args.seed,
            "hparams": vars(args),
            "train_stats": train_stats,
            "eval": eval_res,
        },
    )
    ckpt_path = out.parent / "ebm_multislot.pt"
    torch.save(ebm.state_dict(), ckpt_path)
    print(f"Saved -> {out}")
    print(f"Checkpoint -> {ckpt_path}")


if __name__ == "__main__":
    main()
