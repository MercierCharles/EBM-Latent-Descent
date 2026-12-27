from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig, load_config
from latent_posttrain.eval.metrics import compute_ece, save_run_metrics
from latent_posttrain.methods.ebm import EnergyBasedLatentModule
from latent_posttrain.pipelines.common import (
    TaskSample,
    build_task_samples,
    decode_from_core_seq,
    encode_prompts_left_padded,
)
from latent_posttrain.pipelines.flow_distill import pick_device


def _pad_and_concat_seqs(
    chunks: list[torch.Tensor],
    masks: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad a list of (b, s_i, D) sequence chunks to the global max length and concat."""
    max_s = max(c.shape[1] for c in chunks)
    padded_c: list[torch.Tensor] = []
    padded_m: list[torch.Tensor] = []
    for c, m in zip(chunks, masks, strict=True):
        pad_len = max_s - c.shape[1]
        if pad_len > 0:
            c = F.pad(c, (0, 0, pad_len, 0))
            m = F.pad(m, (pad_len, 0), value=0)
        padded_c.append(c)
        padded_m.append(m)
    return torch.cat(padded_c, dim=0), torch.cat(padded_m, dim=0).bool()


@torch.no_grad()
def collect_ebm_pairs(
    backbone: SplitBackbone,
    tokenizer: Any | None,
    samples: list[TaskSample],
    *,
    max_len: int,
    device: torch.device,
    batch_size: int = 32,
    ctx_source: str = "core",
    keep_h_seq: bool = True,
    direct_only: bool = False,
    collect_step_states: bool = False,
) -> dict[str, Any]:
    """Batched collection of EBM training/eval tuples with left-padded context sequences.

    When `direct_only=True`, skips CoT/wrong-CoT extraction (3-4x faster for outcome-only
    unrolled EBM training on large datasets).

    When `collect_step_states=True`, also encodes each sample's `cot_step_prompts`
    (CoT prefixes truncated after each reasoning step) and stores the post-core
    last-token hidden states as `h_steps` of shape `(N, max_steps, D)`.
    """
    p_list: list[torch.Tensor] = []
    h0_list: list[torch.Tensor] = []
    hp_list: list[torch.Tensor] = []
    hn_list: list[torch.Tensor] = []
    hs_list: list[torch.Tensor] = []
    ctx_chunks: list[torch.Tensor] = []
    h_seq_chunks: list[torch.Tensor] = []
    mask_chunks: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []

    n = len(samples)
    eff_bs = 1 if backbone.is_tiny else max(1, batch_size)

    for start in range(0, n, eff_bs):
        batch = samples[start : start + eff_bs]
        answers = [s.answer for s in batch]

        d_ids, d_mask, tgts = encode_prompts_left_padded(
            [s.direct_prompt for s in batch],
            answers,
            backbone=backbone,
            tokenizer=tokenizer,
            max_len=max_len,
            device=device,
        )
        attn_d = None if backbone.is_tiny else d_mask
        p_d_seq = backbone.run_prelude(d_ids, attention_mask=attn_d)
        h_d_seq = backbone.run_core(p_d_seq, attention_mask=attn_d)

        if not direct_only:
            pos_ids, pos_mask, _ = encode_prompts_left_padded(
                [s.cot_prompt for s in batch],
                answers,
                backbone=backbone,
                tokenizer=tokenizer,
                max_len=max_len * 2,
                device=device,
            )
            neg_ids, neg_mask, _ = encode_prompts_left_padded(
                [s.wrong_cot_prompt for s in batch],
                answers,
                backbone=backbone,
                tokenizer=tokenizer,
                max_len=max_len * 2,
                device=device,
            )
            attn_p = None if backbone.is_tiny else pos_mask
            attn_n = None if backbone.is_tiny else neg_mask
            h_pos_seq = backbone.run_core(
                backbone.run_prelude(pos_ids, attention_mask=attn_p),
                attention_mask=attn_p,
            )
            h_neg_seq = backbone.run_core(
                backbone.run_prelude(neg_ids, attention_mask=attn_n),
                attention_mask=attn_n,
            )
            hp_list.append(h_pos_seq[:, -1, :].detach().cpu())
            hn_list.append(h_neg_seq[:, -1, :].detach().cpu())

        if collect_step_states and not direct_only:
            # Encode each sample's CoT step prefixes to get intermediate hidden states.
            # Flatten all prefixes across the batch, encode once, then unflatten.
            all_step_prompts: list[str] = []
            all_step_answers: list[str] = []
            step_counts: list[int] = []
            for s in batch:
                prompts = s.cot_step_prompts
                step_counts.append(len(prompts))
                all_step_prompts.extend(prompts)
                all_step_answers.extend([s.answer] * len(prompts))
            if all_step_prompts:
                max_steps = max(step_counts) if step_counts else 0
                st_ids, st_mask, _ = encode_prompts_left_padded(
                    all_step_prompts,
                    all_step_answers,
                    backbone=backbone,
                    tokenizer=tokenizer,
                    max_len=max_len * 2,
                    device=device,
                )
                attn_s = None if backbone.is_tiny else st_mask
                h_st_seq = backbone.run_core(
                    backbone.run_prelude(st_ids, attention_mask=attn_s),
                    attention_mask=attn_s,
                )
                h_st_last = h_st_seq[:, -1, :].detach().cpu()  # (total_prefixes, D)
                # Unflatten: reshape to (B, max_steps, D) with zero-padding.
                hidden_d = h_st_last.shape[-1]
                h_steps_padded = torch.zeros(
                    len(batch), max_steps, hidden_d, dtype=h_st_last.dtype
                )
                offset = 0
                for i, cnt in enumerate(step_counts):
                    if cnt > 0:
                        h_steps_padded[i, :cnt] = h_st_last[offset : offset + cnt]
                        offset += cnt
                hs_list.append(h_steps_padded)

        p_list.append(p_d_seq[:, -1, :].detach().cpu())
        h0_list.append(h_d_seq[:, -1, :].detach().cpu())
        tgt_list.append(tgts.cpu())

        ctx_batch = p_d_seq if ctx_source == "prelude" else h_d_seq
        ctx_chunks.append(ctx_batch.detach().cpu())
        mask_chunks.append(d_mask.cpu())
        if keep_h_seq and ctx_source != "core":
            h_seq_chunks.append(h_d_seq.detach().cpu())

    ctx_seq, ctx_mask = _pad_and_concat_seqs(ctx_chunks, mask_chunks)
    data: dict[str, Any] = {
        "ctx_source": ctx_source,
        "direct_only": direct_only,
        "ctx_seq": ctx_seq,
        "ctx_mask": ctx_mask,
        "p": torch.cat(p_list, dim=0),
        "h0": torch.cat(h0_list, dim=0),
        "target_ids": torch.cat(tgt_list, dim=0),
    }
    if not direct_only:
        data["h_pos"] = torch.cat(hp_list, dim=0)
        data["h_neg"] = torch.cat(hn_list, dim=0)
    if hs_list:
        data["h_steps"] = torch.cat(hs_list, dim=0)
        data["num_steps"] = torch.tensor(
            [s.shape[1] for s in hs_list], dtype=torch.long
        )
    if keep_h_seq:
        if ctx_source == "core":
            data["h_seq"] = ctx_seq
        else:
            h_seq, _ = _pad_and_concat_seqs(h_seq_chunks, mask_chunks)
            data["h_seq"] = h_seq
    return data


def _extract_ctx_inputs(
    data: dict[str, Any],
    idx: torch.Tensor,
    *,
    ctx_mode: str,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return `(ctx_seq, ctx_mask)` on `device` for batch indices `idx`."""
    if ctx_mode == "last_token":
        p_b = data["p"][idx].to(device).unsqueeze(1)
        return p_b, None
    ctx_b = data["ctx_seq"][idx].to(device)
    mask_b = data["ctx_mask"][idx].to(device)
    return ctx_b, mask_b


def train_ebm_contrastive(
    ebm: EnergyBasedLatentModule,
    train_data: dict[str, Any],
    eval_data: dict[str, Any],
    *,
    device: torch.device,
    backbone: SplitBackbone | None = None,
    steps: int = 400,
    batch_size: int = 32,
    lr: float = 3e-4,
    ctx_mode: str = "core",
    w_contrastive: float = 1.0,
    contrastive_beta: float = 16.0,
    w_cd: float = 1.0,
    cd_steps: int = 5,
    cd_step_size: float = 0.2,
    cd_eps_rel: float = 0.8,
    w_dsm: float = 1.0,
    dsm_noise_std: float = 0.15,
    use_h0_neg: bool = True,
    use_inbatch_neg: bool = True,
    num_inbatch_neg: int = 4,
    w_coda_ce: float = 0.0,
    unroll_steps: int = 4,
    random_unroll: bool = True,
    w_stat: float = 0.0,
    w_onpolicy_margin: float = 0.0,
    w_process: float = 0.0,
    process_step_size: float | None = None,
    process_eps_rel: float | None = None,
    w_deep_supervision: float = 0.0,
    deep_supervision_decay: float = 1.0,
    log_every: int = 100,
) -> dict[str, float]:
    """Train cross-attention EBM with Contrastive + CD + Score Matching (+ optional Coda CE).

    When `w_process > 0` and `h_steps` is present in the data, adds process supervision:
    intermediate descent states h_1..h_K are matched (MSE in normalized u-space) to the
    post-core hidden states collected at each CoT step boundary, forcing the descent to
    perform ~1 reasoning hop per step instead of jumping straight to the answer.

    When `w_deep_supervision > 0`, adds CE loss at every intermediate descent step
    (not just the final one), with optional geometric decay `deep_supervision_decay`.
    This encourages each descent step to make measurable progress toward the answer.
    """
    rms_scale = ebm.set_latent_scale(train_data["h0"])

    # Keep small/medium datasets resident on GPU for zero-copy indexing.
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

    last_loss = 0.0
    last_dsm = 0.0
    last_score_cos = 0.0
    last_coda_ce = 0.0
    last_process = 0.0
    last_deep_sup = 0.0

    has_cot_pairs = "h_pos" in tr and "h_neg" in tr
    has_step_states = "h_steps" in tr and tr["h_steps"].ndim == 3
    for step_idx in range(steps):
        idx = torch.randint(0, n, (bs,), device=idx_dev)
        ctx_b, mask_b = _extract_ctx_inputs(tr, idx, ctx_mode=ctx_mode, device=device)
        h0_b = tr["h0"][idx].to(device)
        hp_b = tr["h_pos"][idx].to(device) if has_cot_pairs else None
        hn_b = tr["h_neg"][idx].to(device) if has_cot_pairs else None

        ctx_mem, ctx_pool = ebm.encode_context(ctx_b, ctx_mask=mask_b)
        total_loss = h0_b.new_zeros((), dtype=torch.float32)

        # 1. Contrastive energy loss: E(ctx, h_pos) < E(ctx, h_neg)
        if w_contrastive > 0.0 and hp_b is not None and hn_b is not None:
            neg_list = [hn_b]
            if use_h0_neg:
                neg_list.append(h0_b)
            if use_inbatch_neg and bs > 1:
                tgt_b_cpu = tr["target_ids"][idx]
                for shift in range(1, min(num_inbatch_neg, bs - 1) + 1):
                    rolled_hp = torch.roll(hp_b, shifts=shift, dims=0)
                    rolled_tgt = torch.roll(tgt_b_cpu, shifts=shift, dims=0)
                    # Only treat rolled h_pos as negative when its gold answer differs.
                    diff_mask = (rolled_tgt != tgt_b_cpu).to(device).unsqueeze(-1)
                    neg_list.append(torch.where(diff_mask, rolled_hp, hn_b))
            cands = torch.stack([hp_b, *neg_list], dim=1)  # (B, 1 + N_neg, D)
            energies = ebm.energy_from_mem(ctx_mem, ctx_pool, cands, ctx_mask=mask_b)
            e_pos = energies[:, :1]  # (B, 1)
            e_negs = energies[:, 1:]  # (B, N_neg)
            margin_loss = F.softplus(
                contrastive_beta * (e_pos - e_negs) + ebm.margin
            ).mean()
            e_reg = 1e-3 * energies.pow(2).mean()
            total_loss = total_loss + w_contrastive * (margin_loss + e_reg)

        # 2. Contrastive Divergence (CD-K): plug adversarial valleys reached from h0
        if w_cd > 0.0 and cd_steps > 0 and hp_b is not None:
            with torch.no_grad():
                h_cd, _ = ebm.refine_from_mem(
                    ctx_mem.detach(),
                    ctx_pool.detach(),
                    h0_b,
                    steps=cd_steps,
                    step_size=cd_step_size,
                    epsilon=cd_eps_rel,
                    relative_eps=True,
                    ctx_mask=mask_b,
                    create_graph=False,
                )
            e_pair = ebm.energy_from_mem(
                ctx_mem, ctx_pool, torch.stack([hp_b, h_cd.detach()], dim=1), ctx_mask=mask_b
            )
            cd_loss = F.softplus(
                contrastive_beta * (e_pair[:, 0] - e_pair[:, 1]) + ebm.margin
            ).mean()
            total_loss = total_loss + w_cd * cd_loss

        # 3. Denoising / Trajectory Energy Score Matching along h0 -> h_pos
        if w_dsm > 0.0 and hp_b is not None:
            dsm_loss, dsm_diag = ebm.compute_dsm_loss(
                ctx_mem,
                ctx_pool,
                h0_b,
                hp_b,
                ctx_mask=mask_b,
                noise_std=dsm_noise_std,
            )
            total_loss = total_loss + w_dsm * dsm_loss
            last_dsm = dsm_diag["ebm_dsm_loss"]
            last_score_cos = dsm_diag["ebm_score_cos"]

        # 4. Optional Unrolled Differentiable Descent + Frozen Coda CE (+ Process Supervision)
        if (w_coda_ce > 0.0 or w_process > 0.0 or w_deep_supervision > 0.0) and (
            backbone is not None and "h_seq" in tr
        ):
            if random_unroll and unroll_steps > 2:
                k_unroll = int(torch.randint(2, unroll_steps + 1, (1,)).item())
            else:
                k_unroll = unroll_steps

            need_intermediate = (w_process > 0.0 and has_step_states) or (
                w_deep_supervision > 0.0
            )
            unroll_step_size = (
                process_step_size if process_step_size is not None else cd_step_size
            )
            unroll_eps = process_eps_rel if process_eps_rel is not None else cd_eps_rel

            if need_intermediate:
                h_k, _, h_intermediate = ebm.refine_from_mem(
                    ctx_mem,
                    ctx_pool,
                    h0_b,
                    steps=k_unroll,
                    step_size=unroll_step_size,
                    epsilon=unroll_eps,
                    relative_eps=True,
                    ctx_mask=mask_b,
                    create_graph=True,
                    return_intermediate=True,
                )
            else:
                h_k, _ = ebm.refine_from_mem(
                    ctx_mem,
                    ctx_pool,
                    h0_b,
                    steps=k_unroll,
                    step_size=unroll_step_size,
                    epsilon=unroll_eps,
                    relative_eps=True,
                    ctx_mask=mask_b,
                    create_graph=True,
                )
                h_intermediate = None

            # 4a. Frozen Coda CE on the final descended state.
            if w_coda_ce > 0.0:
                h_seq_b = tr["h_seq"][idx].to(device)
                tgt_b = tr["target_ids"][idx].to(device)
                attn_b = None if backbone.is_tiny else tr["ctx_mask"][idx].to(device)
                logits = decode_from_core_seq(backbone, h_seq_b, h_k, attention_mask=attn_b)
                ce_loss = F.cross_entropy(logits.float(), tgt_b)
                total_loss = total_loss + w_coda_ce * ce_loss
                last_coda_ce = float(ce_loss.detach())

                # Stationary-point regularizer: anchor grad_u E(ctx, h_k) -> 0
                # for large-K stability.
                if w_stat > 0.0:
                    scale = ebm.h_rms_scale.to(device=device, dtype=torch.float32)
                    u_end = (h_k.detach().float() / scale).requires_grad_(True)
                    e_end = ebm.energy_from_mem(ctx_mem, ctx_pool, u_end * scale, ctx_mask=mask_b)
                    (g_end,) = torch.autograd.grad(e_end.sum(), u_end, create_graph=True)
                    stat_loss = (float(ebm.hidden_size) * g_end).pow(2).mean()
                    total_loss = total_loss + w_stat * stat_loss

                # CoT-free on-policy energy basin shaping:
                # E(h_k) < E(h0) and E(h_k) < E(h_k + noise).
                if w_onpolicy_margin > 0.0:
                    h_k_det = h_k.detach()
                    scale = ebm.h_rms_scale.to(device=device, dtype=h_k_det.dtype)
                    h_jitter = h_k_det + torch.randn_like(h_k_det) * (0.3 * scale)
                    cands_op = torch.stack([h_k_det, h0_b, h_jitter], dim=1)
                    es_op = ebm.energy_from_mem(ctx_mem, ctx_pool, cands_op, ctx_mask=mask_b)
                    op_loss = F.softplus(
                        contrastive_beta * (es_op[:, :1] - es_op[:, 1:]) + ebm.margin
                    ).mean()
                    total_loss = total_loss + w_onpolicy_margin * op_loss

            # 4b. Deep supervision: CE at every intermediate descent step.
            if w_deep_supervision > 0.0 and h_intermediate is not None:
                h_seq_b = tr["h_seq"][idx].to(device)
                tgt_b = tr["target_ids"][idx].to(device)
                attn_b = None if backbone.is_tiny else tr["ctx_mask"][idx].to(device)
                ds_loss = h0_b.new_zeros((), dtype=torch.float32)
                ds_weight_sum = 0.0
                for k in range(1, k_unroll + 1):
                    h_state_k = h_intermediate[k - 1]  # (B, D)
                    logits_k = decode_from_core_seq(
                        backbone, h_seq_b, h_state_k, attention_mask=attn_b
                    )
                    ce_k = F.cross_entropy(logits_k.float(), tgt_b)
                    # Geometric decay: later steps get higher weight.
                    w_k = deep_supervision_decay ** (k_unroll - k)
                    ds_loss = ds_loss + w_k * ce_k
                    ds_weight_sum += w_k
                ds_loss = ds_loss / max(ds_weight_sum, 1e-6)
                total_loss = total_loss + w_deep_supervision * ds_loss
                last_deep_sup = float(ds_loss.detach())

            # 4c. Process supervision: match intermediate descent states to CoT step states.
            if w_process > 0.0 and has_step_states and h_intermediate is not None:
                hs_b = tr["h_steps"][idx].to(device)  # (B, S, D)
                num_step_targets = hs_b.shape[1]
                scale = ebm.h_rms_scale.to(device=device, dtype=torch.float32)
                process_loss = h0_b.new_zeros((), dtype=torch.float32)
                n_supervised = 0
                for k in range(1, k_unroll + 1):
                    h_state_k = h_intermediate[k - 1].float()  # (B, D)
                    # Map descent step k to CoT step target:
                    #   k=1 -> h_steps[:, 1] (after Step 1), ..., k=S-1 -> h_steps[:, S-1]
                    #   k >= S -> h_pos (final answer state)
                    if k < num_step_targets:
                        target_k = hs_b[:, k, :].float()
                    else:
                        target_k = hp_b.float() if hp_b is not None else hs_b[:, -1, :].float()
                    u_pred = h_state_k / scale
                    u_tgt = target_k / scale
                    process_loss = process_loss + F.mse_loss(u_pred, u_tgt)
                    n_supervised += 1
                if n_supervised > 0:
                    process_loss = process_loss / n_supervised
                    total_loss = total_loss + w_process * process_loss
                    last_process = float(process_loss.detach())

        opt.zero_grad(set_to_none=True)
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(ebm.parameters(), 1.0)
        opt.step()
        sched.step()
        last_loss = float(total_loss.detach())

        if log_every > 0 and ((step_idx + 1) % log_every == 0 or step_idx + 1 == steps):
            print(
                f"  [train step {step_idx + 1:4d}/{steps}] loss={last_loss:.4f} "
                f"dsm={last_dsm:.4f} score_cos={last_score_cos:.3f} "
                f"coda_ce={last_coda_ce:.4f} process={last_process:.4f} "
                f"deep_sup={last_deep_sup:.4f}"
            )

    # Validation energy separation diagnostics (batched, including shortcut-free mismatch).
    ebm.eval()
    n_ev = int(eval_data["h0"].shape[0])
    ev_bs = min(64, n_ev)
    pos_lt_neg = 0
    pos_lt_h0 = 0
    pos_lt_mis = 0
    mis_count = 0
    gap_neg_sum = 0.0
    gap_h0_sum = 0.0
    gap_mis_sum = 0.0
    ev_tgts = eval_data["target_ids"]
    # Build deterministic mismatched-answer index per eval sample (100% consistent CoT negative).
    mis_indices: list[int] = []
    for i in range(n_ev):
        j = (i + 1) % n_ev
        while j != i and int(ev_tgts[j]) == int(ev_tgts[i]):
            j = (j + 1) % n_ev
        mis_indices.append(j)
    mis_idx_t = torch.tensor(mis_indices, dtype=torch.long)

    with torch.no_grad():
        for start in range(0, n_ev, ev_bs):
            idx = torch.arange(start, min(start + ev_bs, n_ev))
            ctx_b, mask_b = _extract_ctx_inputs(eval_data, idx, ctx_mode=ctx_mode, device=device)
            h0_b = eval_data["h0"][idx].to(device)
            hp_b = eval_data["h_pos"][idx].to(device)
            hn_b = eval_data["h_neg"][idx].to(device)
            hm_b = eval_data["h_pos"][mis_idx_t[idx]].to(device)
            ctx_mem, ctx_pool = ebm.encode_context(ctx_b, ctx_mask=mask_b)
            cands = torch.stack([hp_b, hn_b, h0_b, hm_b], dim=1)
            es = ebm.energy_from_mem(ctx_mem, ctx_pool, cands, ctx_mask=mask_b)
            e_p, e_n, e_0, e_m = es[:, 0], es[:, 1], es[:, 2], es[:, 3]
            pos_lt_neg += int((e_p < e_n).sum().item())
            pos_lt_h0 += int((e_p < e_0).sum().item())
            diff_m = ev_tgts[idx] != ev_tgts[mis_idx_t[idx]]
            if diff_m.any():
                dm = diff_m.to(device)
                pos_lt_mis += int((e_p[dm] < e_m[dm]).sum().item())
                gap_mis_sum += float((e_m[dm] - e_p[dm]).sum().item())
                mis_count += int(dm.sum().item())
            gap_neg_sum += float((e_n - e_p).sum().item())
            gap_h0_sum += float((e_0 - e_p).sum().item())

    return {
        "h_rms_scale": round(rms_scale, 4),
        "final_loss": round(last_loss, 5),
        "final_dsm_loss": round(last_dsm, 5),
        "final_score_cos": round(last_score_cos, 4),
        "final_coda_ce": round(last_coda_ce, 5),
        "final_process_loss": round(last_process, 5),
        "final_deep_sup": round(last_deep_sup, 5),
        "val_pair_acc_cot": round(pos_lt_neg / max(n_ev, 1), 4),
        "val_pair_acc_mismatch": round(pos_lt_mis / max(mis_count, 1), 4),
        "val_pair_acc_h0": round(pos_lt_h0 / max(n_ev, 1), 4),
        "val_gap_cot": round(gap_neg_sum / max(n_ev, 1), 4),
        "val_gap_mismatch": round(gap_mis_sum / max(mis_count, 1), 4),
        "val_gap_h0": round(gap_h0_sum / max(n_ev, 1), 4),
    }


@torch.no_grad()
def _eval_latent_states(
    backbone: SplitBackbone,
    eval_data: dict[str, Any],
    h_states: torch.Tensor,
    *,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[float, float, float]:
    """Decode arbitrary candidate bottleneck states `h_states: (N, D)` through frozen Coda."""
    n = int(eval_data["h0"].shape[0])
    eff_bs = 1 if backbone.is_tiny else max(1, batch_size)
    confs: list[float] = []
    corrs: list[int] = []
    ces: list[float] = []

    for start in range(0, n, eff_bs):
        end = min(start + eff_bs, n)
        h_seq_b = eval_data["h_seq"][start:end].to(device)
        mask_b = None if backbone.is_tiny else eval_data["ctx_mask"][start:end].to(device)
        tgt_b = eval_data["target_ids"][start:end].to(device)
        h_b = h_states[start:end].to(device)
        logits = decode_from_core_seq(backbone, h_seq_b, h_b, attention_mask=mask_b).float()
        ce_vec = F.cross_entropy(logits, tgt_b, reduction="none")
        probs = torch.softmax(logits, dim=-1)
        conf_vec, pred_vec = probs.max(dim=-1)
        confs.extend(conf_vec.cpu().tolist())
        corrs.extend((pred_vec == tgt_b).to(torch.int64).cpu().tolist())
        ces.extend(ce_vec.cpu().tolist())

    acc = sum(corrs) / max(n, 1)
    ce = sum(ces) / max(n, 1)
    ece = compute_ece(confs, corrs)
    return acc, ce, ece


@torch.no_grad()
def eval_ebm_sweep(
    backbone: SplitBackbone,
    ebm: EnergyBasedLatentModule,
    eval_data: dict[str, Any],
    *,
    k_grid: list[int],
    eps_grid: list[float],
    step_size: float,
    rerank_n: int,
    ctx_mode: str,
    device: torch.device,
    eval_batch_size: int = 32,
) -> dict[str, Any]:
    """Evaluate Oracle ceilings, Greedy (K=0), EBM Descent (K, eps_rel), and EBM Best-of-N."""
    ebm.eval()
    n = int(eval_data["h0"].shape[0])
    eff_bs = 1 if backbone.is_tiny else max(1, eval_batch_size)

    # Reference ceilings & geometry diagnostics.
    h0_f = eval_data["h0"].float()
    hp_f = eval_data["h_pos"].float()
    hn_f = eval_data["h_neg"].float()
    init_dist_0p = (hp_f - h0_f).norm(dim=-1).clamp(min=1e-6)

    ora_acc, ora_ce, _ = _eval_latent_states(
        backbone, eval_data, eval_data["h_pos"], device=device, batch_size=eff_bs
    )
    wrg_acc, wrg_ce, _ = _eval_latent_states(
        backbone, eval_data, eval_data["h_neg"], device=device, batch_size=eff_bs
    )
    geometry = {
        "mean_h0_norm": round(float(h0_f.norm(dim=-1).mean()), 2),
        "mean_dist_h0_hpos": round(float(init_dist_0p.mean()), 2),
        "mean_dist_hpos_hneg": round(float((hp_f - hn_f).norm(dim=-1).mean()), 2),
        "oracle_hpos_inj_acc": round(ora_acc, 4),
        "oracle_hpos_inj_ce": round(ora_ce, 4),
        "wrong_hneg_inj_acc": round(wrg_acc, 4),
        "wrong_hneg_inj_ce": round(wrg_ce, 4),
    }

    # Precompute context memory once per eval batch.
    ctx_mems: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]] = []
    for start in range(0, n, eff_bs):
        idx = torch.arange(start, min(start + eff_bs, n))
        ctx_b, mask_b = _extract_ctx_inputs(eval_data, idx, ctx_mode=ctx_mode, device=device)
        mem_b, pool_b = ebm.encode_context(ctx_b, ctx_mask=mask_b)
        ctx_mems.append((mem_b, pool_b, mask_b))

    descent_rows: list[dict[str, Any]] = []
    for k in k_grid:
        eps_values = [0.0] if k == 0 else eps_grid
        for eps in eps_values:
            t0 = time.perf_counter()
            refined_chunks: list[torch.Tensor] = []
            drops: list[float] = []

            for b_idx, start in enumerate(range(0, n, eff_bs)):
                end = min(start + eff_bs, n)
                h0_b = eval_data["h0"][start:end].to(device)
                if k == 0:
                    refined_chunks.append(h0_b.cpu())
                    drops.append(0.0)
                else:
                    mem_b, pool_b, mask_b = ctx_mems[b_idx]
                    ref_b, diag = ebm.refine_from_mem(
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
                    refined_chunks.append(ref_b.cpu())
                    drops.append(diag["ebm_energy_drop"] * (end - start))

            h_ref_all = torch.cat(refined_chunks, dim=0)
            acc, ce, ece = _eval_latent_states(
                backbone, eval_data, h_ref_all, device=device, batch_size=eff_bs
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0

            h_ref_f = h_ref_all.float()
            cos_hpos = float(F.cosine_similarity(h_ref_f, hp_f, dim=-1).mean())
            rel_dist = float(((hp_f - h_ref_f).norm(dim=-1) / init_dist_0p).mean())
            h0_norms = h0_f.norm(dim=-1).clamp(min=1e-6)
            delta_rel = float(((h_ref_f - h0_f).norm(dim=-1) / h0_norms).mean())

            descent_rows.append(
                {
                    "mode": "greedy" if k == 0 else "ebm_descent",
                    "K": k,
                    "eps_rel": eps,
                    "acc": round(acc, 4),
                    "ce": round(ce, 4),
                    "ece": round(ece, 4),
                    "cos_hpos": round(cos_hpos, 4),
                    "rel_dist_hpos": round(rel_dist, 4),
                    "delta_rel": round(delta_rel, 4),
                    "mean_energy_drop": round(sum(drops) / max(n, 1), 4),
                    "latency_ms": round(dt_ms, 2),
                }
            )

    # Best-of-N latent reranking baseline using the SAME EBM energy function.
    t0 = time.perf_counter()
    best_chunks: list[torch.Tensor] = []
    noise_rel = eps_grid[len(eps_grid) // 2] if eps_grid else 0.5
    for b_idx, start in enumerate(range(0, n, eff_bs)):
        end = min(start + eff_bs, n)
        h0_b = eval_data["h0"][start:end].to(device)
        mem_b, pool_b, mask_b = ctx_mems[b_idx]
        bsz = h0_b.shape[0]
        h0_norm = h0_b.float().norm(dim=-1, keepdim=True).unsqueeze(1)  # (B, 1, 1)
        noise = torch.randn(
            (bsz, rerank_n - 1, h0_b.shape[-1]), device=device, dtype=torch.float32
        )
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        radii = torch.rand((bsz, rerank_n - 1, 1), device=device) * noise_rel * h0_norm
        perturbed = (h0_b.float().unsqueeze(1) + noise * radii).to(h0_b.dtype)
        cands = torch.cat([h0_b.unsqueeze(1), perturbed], dim=1)  # (B, N, D)
        energies = ebm.energy_from_mem(mem_b, pool_b, cands, ctx_mask=mask_b)  # (B, N)
        best_idx = energies.argmin(dim=-1)  # (B,)
        best_h = cands[torch.arange(bsz, device=device), best_idx]
        best_chunks.append(best_h.cpu())

    h_rr_all = torch.cat(best_chunks, dim=0)
    rr_acc, rr_ce, rr_ece = _eval_latent_states(
        backbone, eval_data, h_rr_all, device=device, batch_size=eff_bs
    )
    rr_ms = (time.perf_counter() - t0) * 1000.0
    rerank_row = {
        "mode": f"ebm_best_of_{rerank_n}",
        "N": rerank_n,
        "acc": round(rr_acc, 4),
        "ce": round(rr_ce, 4),
        "ece": round(rr_ece, 4),
        "latency_ms": round(rr_ms, 2),
    }
    return {"geometry": geometry, "descent": descent_rows, "rerank": rerank_row}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Cross-Attention EBM Latent Descent pipeline")
    parser.add_argument("--config", default=None, help="Optional YAML config")
    parser.add_argument(
        "--backbone", default=None, help="Override backbone (tiny, Qwen3-0.6B, Qwen3-1.7B)"
    )
    parser.add_argument("--prelude-layers", type=int, default=None, help="Override prelude layers")
    parser.add_argument("--core-layers", type=int, default=None, help="Override core layer count")
    parser.add_argument("--task", choices=("multihop", "gsm8k"), default="multihop")
    parser.add_argument("--difficulty", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=64)
    parser.add_argument("--eval-samples", type=int, default=32)
    parser.add_argument("--collect-batch-size", type=int, default=32)
    parser.add_argument("--train-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ctx-source", choices=("core", "prelude", "last_token"), default="core")
    parser.add_argument("--ebm-d-model", type=int, default=512)
    parser.add_argument("--ebm-ctx-layers", type=int, default=2)
    parser.add_argument("--ebm-score-layers", type=int, default=2)
    parser.add_argument("--ebm-dropout", type=float, default=0.0)
    parser.add_argument("--direct-only-train", action="store_true")
    parser.add_argument("--w-contrastive", type=float, default=1.0)
    parser.add_argument("--contrastive-beta", type=float, default=16.0)
    parser.add_argument("--w-cd", type=float, default=1.0)
    parser.add_argument("--cd-steps", type=int, default=5)
    parser.add_argument("--w-dsm", type=float, default=1.0)
    parser.add_argument("--dsm-noise-std", type=float, default=0.15)
    parser.add_argument("--w-coda-ce", type=float, default=0.0)
    parser.add_argument("--unroll-steps", type=int, default=4)
    parser.add_argument("--fixed-unroll", action="store_true")
    parser.add_argument("--w-stat", type=float, default=0.0)
    parser.add_argument("--w-onpolicy-margin", type=float, default=0.0)
    parser.add_argument("--w-process", type=float, default=0.0, help="Process supervision weight")
    parser.add_argument("--process-step-size", type=float, default=None)
    parser.add_argument("--process-eps-rel", type=float, default=None)
    parser.add_argument(
        "--w-deep-supervision",
        type=float,
        default=0.0,
        help="CE loss at every intermediate descent step",
    )
    parser.add_argument("--deep-supervision-decay", type=float, default=1.0)
    parser.add_argument(
        "--collect-step-states",
        action="store_true",
        help="Collect intermediate CoT step hidden states for process supervision",
    )
    parser.add_argument("--no-h0-neg", action="store_true")
    parser.add_argument("--no-inbatch-neg", action="store_true")
    parser.add_argument("--step-size", type=float, default=0.2)
    parser.add_argument("--k-grid", default="0,2,5,10,20", help="Descent step counts K")
    parser.add_argument(
        "--eps-grid", default="0.5,0.8,1.2", help="Relative L2 ball radii eps_rel * ||h0||"
    )
    parser.add_argument("--rerank-n", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="ebm-descent")
    parser.add_argument("--cache-path", default=None, help="Optional .pt cache for collected pairs")
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args(argv)

    if args.config:
        cfg = load_config(args.config)
        b_cfg, m_cfg = cfg.backbone, cfg.method
    else:
        b_cfg = BackboneConfig(
            name="Qwen/Qwen3-0.6B",
            prelude_layers=6,
            core_layers=16,  # Layer 22 (Coda=6) -> 100% oracle bottleneck ceiling on Qwen3-0.6B
            freeze_backbone=True,
            use_lora=False,
        )
        m_cfg = MethodConfig(name="ebm", steps=10)

    if args.backbone is not None:
        b_cfg.name = args.backbone
    if args.prelude_layers is not None:
        b_cfg.prelude_layers = args.prelude_layers
    if args.core_layers is not None:
        b_cfg.core_layers = args.core_layers
    b_cfg.freeze_backbone = True
    b_cfg.use_lora = False

    m_cfg.ebm_d_model = args.ebm_d_model
    m_cfg.ebm_ctx_layers = args.ebm_ctx_layers
    m_cfg.ebm_score_layers = args.ebm_score_layers
    m_cfg.ebm_dropout = args.ebm_dropout
    m_cfg.ebm_step_size = args.step_size

    torch.manual_seed(args.seed)
    device = pick_device()
    backbone = SplitBackbone.from_config(b_cfg, device=device)
    tokenizer = None
    if not backbone.is_tiny:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(b_cfg.name)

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

    collect_ctx_source = "prelude" if args.ctx_source == "prelude" else "core"
    if args.cache_path and Path(args.cache_path).exists():
        cached = torch.load(args.cache_path, weights_only=False)
        train_data, eval_data = cached["train"], cached["eval"]
    else:
        t_col = time.perf_counter()
        train_data = collect_ebm_pairs(
            backbone,
            tokenizer,
            train_samples,
            max_len=256,
            device=device,
            batch_size=args.collect_batch_size,
            ctx_source=collect_ctx_source,
            keep_h_seq=(args.w_coda_ce > 0.0 or collect_ctx_source == "core"),
            direct_only=args.direct_only_train,
            collect_step_states=args.collect_step_states,
        )
        eval_data = collect_ebm_pairs(
            backbone,
            tokenizer,
            eval_samples,
            max_len=256,
            device=device,
            batch_size=args.collect_batch_size,
            ctx_source=collect_ctx_source,
            keep_h_seq=True,
            collect_step_states=args.collect_step_states,
        )
        print(
            f"[collect] {args.train_samples} train / {args.eval_samples} eval "
            f"({collect_ctx_source}) in {time.perf_counter() - t_col:.1f}s"
        )
        if args.cache_path:
            Path(args.cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"train": train_data, "eval": eval_data}, args.cache_path)

    # Keep the compact EBM module in float32 for clean 1st/2nd-order energy gradients.
    ebm = EnergyBasedLatentModule(backbone.hidden_size, m_cfg).to(
        device=device, dtype=torch.float32
    )
    n_params = sum(p.numel() for p in ebm.parameters())

    t_tr = time.perf_counter()
    train_stats = train_ebm_contrastive(
        ebm,
        train_data,
        eval_data,
        device=device,
        backbone=backbone
        if (args.w_coda_ce > 0.0 or args.w_process > 0.0 or args.w_deep_supervision > 0.0)
        else None,
        steps=args.train_steps,
        batch_size=args.batch_size,
        lr=args.lr,
        ctx_mode=args.ctx_source,
        w_contrastive=args.w_contrastive,
        contrastive_beta=args.contrastive_beta,
        w_cd=args.w_cd,
        cd_steps=args.cd_steps,
        cd_step_size=args.step_size,
        w_dsm=args.w_dsm,
        dsm_noise_std=args.dsm_noise_std,
        use_h0_neg=not args.no_h0_neg,
        use_inbatch_neg=not args.no_inbatch_neg,
        w_coda_ce=args.w_coda_ce,
        unroll_steps=args.unroll_steps,
        random_unroll=not args.fixed_unroll,
        w_stat=args.w_stat,
        w_onpolicy_margin=args.w_onpolicy_margin,
        w_process=args.w_process,
        process_step_size=args.process_step_size,
        process_eps_rel=args.process_eps_rel,
        w_deep_supervision=args.w_deep_supervision,
        deep_supervision_decay=args.deep_supervision_decay,
        log_every=max(50, args.train_steps // 10),
    )
    train_sec = round(time.perf_counter() - t_tr, 2)
    train_stats["train_sec"] = train_sec
    train_stats["ebm_params"] = n_params

    k_grid = [int(s.strip()) for s in args.k_grid.split(",") if s.strip()]
    eps_grid = [float(s.strip()) for s in args.eps_grid.split(",") if s.strip()]
    eval_res = eval_ebm_sweep(
        backbone,
        ebm,
        eval_data,
        k_grid=k_grid,
        eps_grid=eps_grid,
        step_size=args.step_size,
        rerank_n=args.rerank_n,
        ctx_mode=args.ctx_source,
        device=device,
        eval_batch_size=args.collect_batch_size,
    )

    geom = eval_res["geometry"]
    print(
        f"[ebm-descent] backbone={b_cfg.name} (L={b_cfg.prelude_layers}+{b_cfg.core_layers}) "
        f"ctx={args.ctx_source} params={n_params / 1e6:.2f}M device={device}"
    )
    print(f"  geometry={geom}")
    print(f"  train={train_stats}")
    for row in eval_res["descent"]:
        print(
            f"  {row['mode']:11s} K={row['K']:2d} eps={row['eps_rel']:.2f} | "
            f"acc={row['acc']:.4f} ce={row['ce']:.4f} ece={row['ece']:.4f} "
            f"cos={row['cos_hpos']:.4f} dist={row['rel_dist_hpos']:.3f} "
            f"drop={row['mean_energy_drop']:.4f} ({row['latency_ms']:.1f}ms)"
        )
    rr = eval_res["rerank"]
    print(
        f"  {rr['mode']:11s} N={rr['N']:2d}          | "
        f"acc={rr['acc']:.4f} ce={rr['ce']:.4f} ece={rr['ece']:.4f} ({rr['latency_ms']:.1f}ms)"
    )

    out = save_run_metrics(
        args.output_dir,
        f"{args.exp_tag}-{args.task}",
        {
            "pipeline": "ebm_descent",
            "backbone": b_cfg.name,
            "prelude_layers": b_cfg.prelude_layers,
            "core_layers": b_cfg.core_layers,
            "ctx_source": args.ctx_source,
            "device": str(device),
            "task": args.task,
            "difficulty": args.difficulty,
            "seed": args.seed,
            "train_samples": args.train_samples,
            "eval_samples": args.eval_samples,
            "hparams": {
                "train_steps": args.train_steps,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "ebm_d_model": args.ebm_d_model,
                "ebm_ctx_layers": args.ebm_ctx_layers,
                "ebm_score_layers": args.ebm_score_layers,
                "w_contrastive": args.w_contrastive,
                "w_cd": args.w_cd,
                "cd_steps": args.cd_steps,
                "w_dsm": args.w_dsm,
                "dsm_noise_std": args.dsm_noise_std,
                "w_coda_ce": args.w_coda_ce,
                "unroll_steps": args.unroll_steps,
                "step_size": args.step_size,
                "w_process": args.w_process,
                "w_onpolicy_margin": args.w_onpolicy_margin,
                "w_stat": args.w_stat,
                "w_deep_supervision": args.w_deep_supervision,
                "deep_supervision_decay": args.deep_supervision_decay,
            },
            "train_stats": train_stats,
            "eval": eval_res,
        },
    )
    # Save EBM checkpoint for downstream eval (selective prediction, etc.).
    ckpt_path = out.parent / "ebm.pt"
    torch.save(ebm.state_dict(), ckpt_path)
    print(f"Saved metrics -> {out}")
    print(f"Saved checkpoint -> {ckpt_path}")
