"""Pretrained-initialized Energy-Based Latent Descent (single-stage & curriculum).

Supports:
- Direct training on cached datasets (GSM8K 4k, multihop 8k/32k, Qwen3-1.7B, etc.)
- Multi-stage curriculum training (e.g., multihop D=1 -> D=2 -> D=4) evaluated on the
  exact same held-out test split with per-hop-depth breakdown.
- Built-in Best-of-N reranking and Selective Prediction / Abstention AUROC evaluation.
"""

from __future__ import annotations

import argparse
import math
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import compute_ece, save_run_metrics
from latent_posttrain.methods.ebm_pretrained import PretrainedEnergyModule
from latent_posttrain.pipelines.common import decode_from_core_seq
from latent_posttrain.pipelines.ebm_descent import _eval_latent_states
from latent_posttrain.pipelines.flow_distill import pick_device
from latent_posttrain.tasks.multihop import generate_multihop_dataset


def _compute_multihop_eval_depths(n_eval: int, difficulty: int, seed: int) -> list[int]:
    exs = generate_multihop_dataset(num_samples=n_eval, difficulty=difficulty, seed=seed)
    n_vars = min(6, max(3, difficulty))
    names = ["a", "b", "c", "d", "e", "f"][:n_vars]
    depths: list[int] = []
    for ex in exs:
        lines = ex.prompt.splitlines()
        tvar = lines[-1].split("What is ")[1].split("?")[0].strip()
        d = {v: 0 for v in names}
        for line in lines[1:-1]:
            dst, rhs = line.split(" = ")
            src = rhs.split("(")[1].split()[0]
            d[dst.strip()] = d[src.strip()] + 1
        depths.append(d[tvar])
    return depths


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


def train_stage(
    ebm: PretrainedEnergyModule,
    backbone: SplitBackbone,
    train_data: dict[str, Any],
    *,
    device: torch.device,
    steps: int,
    batch_size: int,
    ctx_lr: float,
    head_lr: float,
    w_coda_ce: float,
    w_dsm: float,
    w_contrastive: float,
    contrastive_beta: float,
    unroll_steps: int,
    step_size: float,
    eps_rel: float,
    stage_label: str,
    sample_probs: torch.Tensor | None = None,
    log_every: int = 200,
) -> dict[str, float]:
    n = int(train_data["h0"].shape[0])
    bs = min(batch_size, n)
    ctx_bytes = train_data["ctx_seq"].numel() * train_data["ctx_seq"].element_size()
    resident_gpu = device.type == "cuda" and ctx_bytes < 2 * 1024**3
    tr: dict[str, Any] = {
        k: (v.to(device) if isinstance(v, torch.Tensor) and resident_gpu else v)
        for k, v in train_data.items()
    }
    idx_dev = device if resident_gpu else torch.device("cpu")
    probs_dev = sample_probs.to(idx_dev) if sample_probs is not None else None
    has_cot = "h_pos" in tr and "h_neg" in tr

    ebm.train()
    opt = torch.optim.AdamW(ebm.parameter_groups(ctx_lr=ctx_lr, head_lr=head_lr, weight_decay=0.01))
    warmup = max(1, min(50, steps // 10))

    def _lr_mult(step_idx: int) -> float:
        if step_idx < warmup:
            return float(step_idx + 1) / float(warmup)
        prog = (step_idx - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    last_ce = 0.0
    last_dsm = 0.0
    last_cos = 0.0
    t0 = time.perf_counter()

    for step_idx in range(steps):
        if probs_dev is not None:
            idx = torch.multinomial(probs_dev, bs, replacement=True)
        else:
            idx = torch.randint(0, n, (bs,), device=idx_dev)
        ctx_b = tr["ctx_seq"][idx].to(device)
        mask_b = tr["ctx_mask"][idx].to(device)
        h0_b = tr["h0"][idx].to(device)
        h_seq_b = tr["h_seq"][idx].to(device)
        tgt_b = tr["target_ids"][idx].to(device)
        hp_b = tr["h_pos"][idx].to(device) if has_cot else None
        hn_b = tr["h_neg"][idx].to(device) if has_cot else None

        mem = ebm.encode_context(backbone, ctx_b, ctx_mask=mask_b)
        total_loss = h0_b.new_zeros((), dtype=torch.float32)

        # 1. Contrastive margin loss on (h_pos vs h_neg, h0)
        if w_contrastive > 0.0 and hp_b is not None and hn_b is not None:
            cands = torch.stack([hp_b, hn_b, h0_b], dim=1)
            es = ebm.energy_from_mem(mem, cands, ctx_mask=mask_b)
            margin_loss = F.softplus(
                contrastive_beta * (es[:, :1] - es[:, 1:]) + ebm.margin
            ).mean()
            total_loss = total_loss + w_contrastive * margin_loss

        # 2. Denoising Score Matching along h0 -> h_pos
        if w_dsm > 0.0 and hp_b is not None:
            dsm_loss, dsm_diag = ebm.compute_dsm_loss(
                mem, h0_b, hp_b, ctx_mask=mask_b, noise_std=0.15
            )
            total_loss = total_loss + w_dsm * dsm_loss
            last_dsm = dsm_diag["ebm_dsm_loss"]
            last_cos = dsm_diag["ebm_score_cos"]

        # 3. Unrolled Differentiable Descent + Frozen Coda CE
        if w_coda_ce > 0.0:
            k_u = (
                int(torch.randint(2, unroll_steps + 1, (1,)).item())
                if unroll_steps > 2
                else unroll_steps
            )
            h_k, _ = ebm.refine_from_mem(
                mem,
                h0_b,
                steps=k_u,
                step_size=step_size,
                epsilon=eps_rel,
                relative_eps=True,
                ctx_mask=mask_b,
                create_graph=True,
            )
            attn_b = None if backbone.is_tiny else mask_b
            logits = decode_from_core_seq(backbone, h_seq_b, h_k, attention_mask=attn_b)
            ce_loss = F.cross_entropy(logits.float(), tgt_b)
            total_loss = total_loss + w_coda_ce * ce_loss
            last_ce = float(ce_loss.detach())

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(ebm.parameters(), 1.0)
        opt.step()
        sched.step()

        if log_every > 0 and ((step_idx + 1) % log_every == 0 or step_idx + 1 == steps):
            dt = time.perf_counter() - t0
            print(
                f"  [{stage_label} {step_idx + 1:4d}/{steps} {dt:5.1f}s] "
                f"loss={float(total_loss.detach()):.4f} ce={last_ce:.4f} "
                f"dsm={last_dsm:.4f} score_cos={last_cos:.3f}"
            )

    return {
        "stage": stage_label,
        "steps": steps,
        "train_sec": round(time.perf_counter() - t0, 2),
        "final_ce": round(last_ce, 5),
        "final_dsm": round(last_dsm, 5),
        "final_score_cos": round(last_cos, 4),
    }


@torch.no_grad()
def evaluate_full(
    backbone: SplitBackbone,
    ebm: PretrainedEnergyModule,
    eval_data: dict[str, Any],
    *,
    device: torch.device,
    k_grid: list[int],
    eps_grid: list[float],
    step_size: float,
    rerank_n: int,
    eval_depths: list[int] | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    ebm.eval()
    n = int(eval_data["h0"].shape[0])
    eff_bs = 1 if backbone.is_tiny else max(1, batch_size)

    h0_f = eval_data["h0"].float()
    hp_f = eval_data["h_pos"].float() if "h_pos" in eval_data else None
    init_dist = (hp_f - h0_f).norm(dim=-1).clamp(min=1e-6) if hp_f is not None else None

    geometry: dict[str, Any] = {"mean_h0_norm": round(float(h0_f.norm(dim=-1).mean()), 2)}
    if "h_pos" in eval_data:
        ora_acc, ora_ce, _ = _eval_latent_states(
            backbone, eval_data, eval_data["h_pos"], device=device, batch_size=eff_bs
        )
        geometry["oracle_hpos_inj_acc"] = round(ora_acc, 4)
        geometry["oracle_hpos_inj_ce"] = round(ora_ce, 4)

    # Precompute context memories once.
    mems: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
    for start in range(0, n, eff_bs):
        end = min(start + eff_bs, n)
        ctx_b = eval_data["ctx_seq"][start:end].to(device)
        mask_b = eval_data["ctx_mask"][start:end].to(device)
        mem_b = ebm.encode_context(backbone, ctx_b, ctx_mask=mask_b)
        mems.append((mem_b, mask_b))

    descent_rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    best_h_all: torch.Tensor | None = None
    best_energies: list[float] = []

    for k in k_grid:
        eps_vals = [0.0] if k == 0 else eps_grid
        for eps in eps_vals:
            t0 = time.perf_counter()
            chunks: list[torch.Tensor] = []
            drops: list[float] = []
            e_list: list[float] = []
            for b_idx, start in enumerate(range(0, n, eff_bs)):
                end = min(start + eff_bs, n)
                h0_b = eval_data["h0"][start:end].to(device)
                mem_b, mask_b = mems[b_idx]
                if k == 0:
                    ref_b = h0_b
                    drop_v = 0.0
                else:
                    ref_b, diag = ebm.refine_from_mem(
                        mem_b,
                        h0_b,
                        steps=k,
                        step_size=step_size,
                        epsilon=eps,
                        relative_eps=True,
                        ctx_mask=mask_b,
                        create_graph=False,
                    )
                    drop_v = diag["ebm_energy_drop"]
                e_b = ebm.energy_from_mem(mem_b, ref_b, ctx_mask=mask_b)
                chunks.append(ref_b.cpu())
                drops.append(drop_v * (end - start))
                e_list.extend(e_b.float().cpu().tolist())

            h_all = torch.cat(chunks, dim=0)
            # Decode with per-sample predictions for depth breakdown & selective prediction.
            confs: list[float] = []
            corrs: list[int] = []
            ces: list[float] = []
            for start in range(0, n, eff_bs):
                end = min(start + eff_bs, n)
                h_seq_b = eval_data["h_seq"][start:end].to(device)
                mask_b = None if backbone.is_tiny else eval_data["ctx_mask"][start:end].to(device)
                tgt_b = eval_data["target_ids"][start:end].to(device)
                lg = decode_from_core_seq(
                    backbone, h_seq_b, h_all[start:end].to(device), attention_mask=mask_b
                ).float()
                ce_v = F.cross_entropy(lg, tgt_b, reduction="none")
                probs = torch.softmax(lg, dim=-1)
                cf_v, pr_v = probs.max(dim=-1)
                confs.extend(cf_v.cpu().tolist())
                corrs.extend((pr_v == tgt_b).to(torch.int64).cpu().tolist())
                ces.extend(ce_v.cpu().tolist())

            dt_ms = (time.perf_counter() - t0) * 1000.0
            acc = sum(corrs) / max(n, 1)
            ce = sum(ces) / max(n, 1)
            ece = compute_ece(confs, corrs)

            row: dict[str, Any] = {
                "mode": "greedy" if k == 0 else "ebm_descent",
                "K": k,
                "eps_rel": eps,
                "acc": round(acc, 4),
                "ce": round(ce, 4),
                "ece": round(ece, 4),
                "mean_energy_drop": round(sum(drops) / max(n, 1), 4),
                "latency_ms": round(dt_ms, 2),
            }
            if hp_f is not None and init_dist is not None:
                hf = h_all.float()
                row["cos_hpos"] = round(float(F.cosine_similarity(hf, hp_f, dim=-1).mean()), 4)
                rel_d = ((hp_f - hf).norm(dim=-1) / init_dist).mean()
                row["rel_dist_hpos"] = round(float(rel_d), 4)
            if eval_depths is not None:
                by_d = {}
                for dep in sorted(set(eval_depths)):
                    idxs = [i for i, dd in enumerate(eval_depths) if dd == dep]
                    by_d[f"d{dep}"] = round(sum(corrs[i] for i in idxs) / len(idxs), 4)
                row["by_depth"] = by_d

            descent_rows.append(row)
            if k > 0 and (best_row is None or acc > best_row["acc"]):
                best_row = {**row, "_confs": confs, "_corrs": corrs}
                best_h_all = h_all
                best_energies = e_list

    # Best-of-N reranking using the exact same scalar energy E(ctx, h).
    t0 = time.perf_counter()
    rr_chunks: list[torch.Tensor] = []
    noise_rel = eps_grid[len(eps_grid) // 2] if eps_grid else 0.8
    for b_idx, start in enumerate(range(0, n, eff_bs)):
        end = min(start + eff_bs, n)
        h0_b = eval_data["h0"][start:end].to(device)
        mem_b, mask_b = mems[b_idx]
        bsz = h0_b.shape[0]
        h0_norm = h0_b.float().norm(dim=-1, keepdim=True).unsqueeze(1)
        noise = torch.randn((bsz, rerank_n - 1, h0_b.shape[-1]), device=device)
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        radii = torch.rand((bsz, rerank_n - 1, 1), device=device) * noise_rel * h0_norm
        cands = torch.cat(
            [h0_b.unsqueeze(1), (h0_b.float().unsqueeze(1) + noise * radii).to(h0_b.dtype)], dim=1
        )
        es = ebm.energy_from_mem(mem_b, cands, ctx_mask=mask_b)
        best_i = es.argmin(dim=-1)
        rr_chunks.append(cands[torch.arange(bsz, device=device), best_i].cpu())
    rr_acc, rr_ce, rr_ece = _eval_latent_states(
        backbone, eval_data, torch.cat(rr_chunks, dim=0), device=device, batch_size=eff_bs
    )
    rerank_row = {
        "mode": f"ebm_best_of_{rerank_n}",
        "N": rerank_n,
        "acc": round(rr_acc, 4),
        "ce": round(rr_ce, 4),
        "ece": round(rr_ece, 4),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }

    # Selective prediction on best descent setting.
    sel_pred: dict[str, Any] = {}
    if best_row is not None and best_h_all is not None:
        confs_b: list[float] = best_row["_confs"]
        corrs_b: list[int] = best_row["_corrs"]
        e_mean = statistics.mean(best_energies)
        e_std = statistics.stdev(best_energies) or 1.0
        combined = [(e - e_mean) / e_std - c for e, c in zip(best_energies, confs_b, strict=True)]
        paired = sorted(zip(combined, corrs_b, strict=True), key=lambda x: x[0])
        sel_pred = {
            "K": best_row["K"],
            "eps_rel": best_row["eps_rel"],
            "auroc_conf": round(_error_auroc(confs_b, corrs_b, higher_means_error=False), 4),
            "auroc_energy": round(_error_auroc(best_energies, corrs_b, higher_means_error=True), 4),
            "auroc_combined": round(_error_auroc(combined, corrs_b, higher_means_error=True), 4),
            "acc_at_50pct": round(
                sum(c for _, c in paired[: max(1, n // 2)]) / max(1, n // 2), 4
            ),
            "acc_at_30pct": round(
                sum(c for _, c in paired[: max(1, int(n * 0.3))]) / max(1, int(n * 0.3)), 4
            ),
            "acc_at_20pct": round(
                sum(c for _, c in paired[: max(1, int(n * 0.2))]) / max(1, int(n * 0.2)), 4
            ),
        }

    return {
        "geometry": geometry,
        "descent": descent_rows,
        "rerank": rerank_row,
        "selective_prediction": sel_pred,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrained-initialized EBM Latent Descent")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--num-ctx-layers", type=int, default=6)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--xattn-gamma", type=float, default=1.0)
    parser.add_argument("--task", choices=("multihop", "gsm8k"), default="multihop")
    parser.add_argument("--difficulty", type=int, default=4)
    parser.add_argument(
        "--curriculum-caches",
        required=True,
        help="Comma-separated .pt cache paths (1 for single-stage, multiple for curriculum)",
    )
    parser.add_argument(
        "--stage-steps",
        required=True,
        help="Comma-separated training step counts matching --curriculum-caches",
    )
    parser.add_argument(
        "--depth-weights",
        default=None,
        help=(
            "Optional semicolon-separated per-stage depth weights for in-distribution multihop "
            "curriculum, e.g. '0.15,0.85,0,0,0;0.10,0.35,0.55,0,0;0.15,0.40,0.35,0.08,0.02'"
        ),
    )
    parser.add_argument("--eval-cache", default=None, help="Optional explicit eval cache path")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ctx-lr", type=float, default=1e-4)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--w-coda-ce", type=float, default=1.0)
    parser.add_argument("--w-dsm", type=float, default=0.5)
    parser.add_argument("--w-contrastive", type=float, default=0.2)
    parser.add_argument("--contrastive-beta", type=float, default=16.0)
    parser.add_argument("--unroll-steps", type=int, default=8)
    parser.add_argument("--step-size", type=float, default=0.25)
    parser.add_argument("--eps-rel", type=float, default=1.2)
    parser.add_argument("--ebm-d-model", type=int, default=512)
    parser.add_argument("--ebm-dropout", type=float, default=0.05)
    parser.add_argument("--k-grid", default="0,1,2,4,8,16,32")
    parser.add_argument("--eps-grid", default="0.8,1.2,2.0")
    parser.add_argument("--rerank-n", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="ebm-pretrained")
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

    cache_paths = [p.strip() for p in args.curriculum_caches.split(",") if p.strip()]
    stage_steps = [int(s.strip()) for s in args.stage_steps.split(",") if s.strip()]
    depth_stage_specs: list[list[float]] | None = None
    if args.depth_weights:
        depth_stage_specs = [
            [float(x) for x in spec.split(",") if x.strip()]
            for spec in args.depth_weights.split(";")
            if spec.strip()
        ]
        assert len(depth_stage_specs) == len(stage_steps), (
            "depth-weights stages must match stage-steps"
        )
        if len(cache_paths) == 1 and len(stage_steps) > 1:
            cache_paths = cache_paths * len(stage_steps)
    assert len(cache_paths) == len(stage_steps), "curriculum-caches and stage-steps must match"

    eval_cache_path = args.eval_cache or cache_paths[-1]
    eval_data = torch.load(eval_cache_path, weights_only=False)["eval"]

    m_cfg = MethodConfig(
        name="ebm",
        steps=args.unroll_steps,
        ebm_d_model=args.ebm_d_model,
        ebm_score_layers=2,
        ebm_dropout=args.ebm_dropout,
        ebm_step_size=args.step_size,
        ebm_epsilon=args.eps_rel,
    )
    use_bf16 = not backbone.is_tiny and device.type == "cuda"
    ctx_dtype = torch.bfloat16 if use_bf16 else torch.float32
    ebm = PretrainedEnergyModule(
        backbone,
        m_cfg,
        num_ctx_layers=args.num_ctx_layers,
        xattn_gamma=args.xattn_gamma,
        use_lora=args.use_lora,
        lora_rank=args.lora_rank,
    ).move_to_device(device, ctx_dtype=ctx_dtype)
    ebm.set_latent_scale(eval_data["h0"])

    n_params = sum(p.numel() for p in ebm.parameters())
    n_trainable = sum(p.numel() for p in ebm.parameters() if p.requires_grad)
    print(
        f"[pretrained-ebm] backbone={args.backbone} L={args.prelude_layers}+{args.core_layers} "
        f"ctx_layers={len(ebm.ctx_layers)} lora={args.use_lora}(r={args.lora_rank}) "
        f"gamma={args.xattn_gamma} trainable={n_trainable / 1e6:.2f}M / {n_params / 1e6:.2f}M"
    )

    eval_depths = (
        _compute_multihop_eval_depths(
            int(eval_data["h0"].shape[0]), args.difficulty, args.seed + 1000
        )
        if args.task == "multihop"
        else None
    )

    stage_logs: list[dict[str, float]] = []
    cached_tr_path: str | None = None
    tr_data: dict[str, Any] | None = None
    tr_depths: list[int] | None = None
    for s_idx, (c_path, n_steps) in enumerate(zip(cache_paths, stage_steps, strict=True)):
        print(f"\n--- Stage {s_idx + 1}/{len(cache_paths)}: {c_path} ({n_steps} steps) ---")
        if cached_tr_path != c_path:
            tr_data = torch.load(c_path, weights_only=False)["train"]
            cached_tr_path = c_path
            tr_depths = (
                _compute_multihop_eval_depths(
                    int(tr_data["h0"].shape[0]), args.difficulty, args.seed
                )
                if (depth_stage_specs is not None and args.task == "multihop")
                else None
            )
        assert tr_data is not None
        if s_idx == 0:
            ebm.set_latent_scale(tr_data["h0"])

        sample_probs: torch.Tensor | None = None
        if depth_stage_specs is not None and tr_depths is not None:
            dw = depth_stage_specs[s_idx]
            counts = [max(1, sum(1 for d in tr_depths if d == dep)) for dep in range(len(dw))]
            # Assign per-sample probability so total probability of each depth equals dw[dep].
            raw_w = [
                (dw[d] / counts[d]) if d < len(dw) else 0.0 for d in tr_depths
            ]
            sample_probs = torch.tensor(raw_w, dtype=torch.float32)
            sample_probs = sample_probs / sample_probs.sum()
            print(f"  Using depth-weighted curriculum: {dw}")

        st = train_stage(
            ebm,
            backbone,
            tr_data,
            device=device,
            steps=n_steps,
            batch_size=args.batch_size,
            ctx_lr=args.ctx_lr,
            head_lr=args.head_lr,
            w_coda_ce=args.w_coda_ce,
            w_dsm=args.w_dsm,
            w_contrastive=args.w_contrastive,
            contrastive_beta=args.contrastive_beta,
            unroll_steps=args.unroll_steps,
            step_size=args.step_size,
            eps_rel=args.eps_rel,
            stage_label=f"S{s_idx + 1}:{Path(c_path).stem}",
            sample_probs=sample_probs,
            log_every=max(50, n_steps // 5),
        )
        # Quick stage-end eval snapshot at K=8 on target eval split.
        if len(cache_paths) > 1:
            snap = evaluate_full(
                backbone,
                ebm,
                eval_data,
                device=device,
                k_grid=[8],
                eps_grid=[args.eps_rel],
                step_size=args.step_size,
                rerank_n=4,
                eval_depths=eval_depths,
            )["descent"][0]
            d_str = ""
            if "by_depth" in snap:
                d_str = " | " + " ".join(
                    f"{k}={v * 100:4.1f}%" for k, v in snap["by_depth"].items()
                )
            print(
                f"  >>> After Stage {s_idx + 1} (K=8 on target eval): "
                f"acc={snap['acc'] * 100:.2f}% ce={snap['ce']:.4f}{d_str}"
            )
            st["stage_eval_acc"] = snap["acc"]
        stage_logs.append(st)
        if s_idx + 1 < len(cache_paths) and cache_paths[s_idx + 1] != c_path:
            tr_data = None
            cached_tr_path = None
            if device.type == "cuda":
                torch.cuda.empty_cache()

    k_grid = [int(s) for s in args.k_grid.split(",") if s]
    eps_grid = [float(s) for s in args.eps_grid.split(",") if s]
    eval_res = evaluate_full(
        backbone,
        ebm,
        eval_data,
        device=device,
        k_grid=k_grid,
        eps_grid=eps_grid,
        step_size=args.step_size,
        rerank_n=args.rerank_n,
        eval_depths=eval_depths,
    )

    print(f"\n=== Pretrained EBM Results ({args.exp_tag}) ===")
    print(f"geometry={eval_res['geometry']}")
    for row in eval_res["descent"]:
        d_str = ""
        if "by_depth" in row:
            d_str = " | " + " ".join(f"{k}={v * 100:4.1f}%" for k, v in row["by_depth"].items())
        cos_str = (
            f" cos={row['cos_hpos']:.4f} dist={row['rel_dist_hpos']:.3f}"
            if "cos_hpos" in row
            else ""
        )
        print(
            f"  {row['mode']:11s} K={row['K']:2d} eps={row['eps_rel']:.2f} | "
            f"acc={row['acc']:.4f} ce={row['ce']:.4f} ece={row['ece']:.4f}{cos_str} "
            f"drop={row['mean_energy_drop']:.4f} ({row['latency_ms']:.1f}ms){d_str}"
        )
    rr = eval_res["rerank"]
    print(
        f"  {rr['mode']:11s} N={rr['N']:2d}          | "
        f"acc={rr['acc']:.4f} ce={rr['ce']:.4f} ece={rr['ece']:.4f} ({rr['latency_ms']:.1f}ms)"
    )
    print(f"  selective_prediction={eval_res['selective_prediction']}")

    out = save_run_metrics(
        args.output_dir,
        f"{args.exp_tag}-{args.task}",
        {
            "pipeline": "pretrained_ebm",
            "backbone": args.backbone,
            "task": args.task,
            "difficulty": args.difficulty,
            "ebm_params": n_params,
            "hparams": vars(args),
            "stages": stage_logs,
            "eval": eval_res,
        },
    )
    ckpt_path = out.parent / "ebm_pretrained.pt"
    torch.save(ebm.state_dict(), ckpt_path)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
