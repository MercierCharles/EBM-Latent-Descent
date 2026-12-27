"""Benchmark: L28 Multimodal Free-Energy EBM + Semantic Barrier vs LoRA Merge (0.6B & 1.7B).

Compares on ALL 1,172 ARC-Challenge test questions (ZERO joint retraining):
  1. `LoRA Merge` (concatenated prompt x_arc + x_rule, dW_science + w * dW_policy)
  2. `L28-MM-EBM + SemanticBarrierEBM` (ZERO prompt concatenation! Exact Bayes' rule in
     continuous Layer-final latent space at w=1.0) across:
     - Scenario A (2-Energy): E_science(x_arc, z) + w * E_policy(x_rule_2forb, z)
     - Scenario A (3-Energy Simultaneous): E_sci(x_arc, z) + w*E_pol(forb1, z) + w*E_pol(forb2, z)
     - Scenario B (Conflict — Top-1 Science Answer Forbidden): 2nd-Best Recovery & Compliance
  Both Single-Chain continuous GD and Multi-Chain parallel EBM descent!
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from benchmark_b0_lora_vs_ebm import B0LoRACoda, compute_ece, train_b0_lora
from benchmark_energy_composition import (
    _CHOICES,
    _encode_prompt_list,
    _load_arc_test_texts,
    _make_rule_text,
    _score_preds,
    merge_b0_loras,
    train_policy_lora,
)
from benchmark_l28_multimodal_composition import (
    _build_l28_policy_dataset,
    _compute_z0,
    train_l28_multimodal_science_ebm,
)
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
    decode_coda_hidden_fp32,
)
from latent_posttrain.pipelines.flow_distill import pick_device


def train_semantic_barrier(
    barrier: SemanticBarrierEBM,
    backbone: SplitBackbone,
    pol_data: dict[str, Any],
    choice_t: torch.Tensor,
    *,
    device: torch.device,
    steps: int = 250,
    batch_size: int = 32,
) -> None:
    """Train SemanticBarrierEBM ONLY on synthetic rules (full-vocab hard-neg BCE, ZERO ARC!)."""
    n = int(pol_data["rule_seq"].shape[0])
    barrier.train()
    opt = torch.optim.AdamW(barrier.parameter_groups(ctx_lr=2e-4, head_lr=2e-2, weight_decay=0.01))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    t0 = time.perf_counter()

    for step_i in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        r_seq = pol_data["rule_seq"][idx].to(device)
        r_mask = pol_data["rule_mask"][idx].to(device)
        allow_b = pol_data["allowed_mask"][idx].to(device)  # (B, 4): 1=allowed, 0=forbidden

        mem = barrier.encode_context(backbone, r_seq, ctx_mask=r_mask)
        logits = mem["forb_logits"]  # (B, V)
        bsz, vocab = logits.shape

        # Build full-vocab positive mask for the forbidden token IDs of each synthetic rule.
        forb_mask = torch.zeros((bsz, vocab), device=device, dtype=torch.bool)
        for c_i in range(4):
            is_forb = allow_b[:, c_i] < 0.5
            forb_mask[is_forb, choice_t[c_i]] = True

        # Positive BCE on forbidden tokens (target = 1.0)
        pos_logits = logits[forb_mask]
        loss_pos = F.binary_cross_entropy_with_logits(pos_logits, torch.ones_like(pos_logits))

        # Hard-negative BCE across ALL 151,936 non-forbidden tokens (top-32 highest logits!)
        neg_logits_all = logits.masked_fill(forb_mask, -1e9)
        hard_negs = neg_logits_all.topk(32, dim=-1).values
        loss_hard_neg = F.binary_cross_entropy_with_logits(hard_negs, torch.zeros_like(hard_negs))

        # Global negative regularizer across the full vocabulary
        mean_neg = F.softplus(neg_logits_all.masked_fill(forb_mask, -30.0)).mean()
        loss = loss_pos + 1.5 * loss_hard_neg + 0.5 * mean_neg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(barrier.parameters(), 1.0)
        opt.step()
        sched.step()

        if (step_i + 1) % 50 == 0 or step_i + 1 == steps:
            dt = time.perf_counter() - t0
            print(
                f"  [SemanticBarrier {step_i + 1:3d}/{steps} {dt:4.1f}s] "
                f"pos={float(loss_pos.detach()):.4f} hard_neg={float(loss_hard_neg.detach()):.4f}"
            )


@torch.no_grad()
def compose_semantic_ebm(
    backbone: SplitBackbone,
    e_sci: MultimodalPretrainedEBM,
    e_pol: SemanticBarrierEBM,
    mem_sci: dict[str, torch.Tensor],
    pol_list: list[dict[str, torch.Tensor]],
    mask_sci: torch.Tensor,
    z0: torch.Tensor,
    *,
    w_pol: float,
    steps: int = 8,
    step_size: float = 0.35,
    eps_rel: float = 1.0,
    multi_chain: bool = True,
) -> torch.Tensor:
    """Pure test-time compositional continuous EBM descent on Layer-final shared manifold:

        E_total(z) = E_science(x_arc, z) + w_pol * sum_j E_policy(x_rule_j, z)
    """
    scale = e_sci.h_rms_scale.to(device=z0.device, dtype=torch.float32)
    u_anchor = z0.detach().float() / scale
    if multi_chain:
        u = mem_sci["mus"].detach().clone()
        u_ref = u_anchor.unsqueeze(1)
    else:
        u = u_anchor.clone()
        u_ref = u_anchor
    max_u_norm = eps_rel * u_ref.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    dim = float(e_sci.hidden_size)
    curv = (2.0 * mem_sci["inv_2sig2"]).clamp(min=1.0)
    curv_view = curv.view(-1, 1, 1) if multi_chain else curv.view(-1, 1)

    def _total_e(z_var: torch.Tensor) -> torch.Tensor:
        et = e_sci.energy_from_mem(mem_sci, z_var, ctx_mask=mask_sci)
        if w_pol > 0.0 and pol_list:
            z_3d = z_var.unsqueeze(1) if z_var.ndim == 2 else z_var
            p_z = F.softmax(decode_coda_hidden_fp32(backbone, z_3d), dim=-1)
            for mem_p in pol_list:
                ep = e_pol.energy_from_probs(mem_p, p_z)
                if z_var.ndim == 2:
                    ep = ep.squeeze(1)
                et = et + w_pol * ep
        return et

    with torch.enable_grad():
        for _ in range(steps):
            u_var = u.detach().requires_grad_(True)
            e_tot = _total_e(u_var * scale)
            (grad_u,) = torch.autograd.grad(e_tot.sum(), u_var, create_graph=False)
            g = (dim * grad_u.detach()) / curv_view
            g_rms = (g.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
            g = g * torch.clamp(5.0 / g_rms, max=1.0)
            u_next = u_var.detach() - step_size * g
            delta_u = u_next - u_ref
            d_norm = (delta_u.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
            u = u_ref + delta_u * torch.clamp(max_u_norm / d_norm, max=1.0)
        e_tot_f = _total_e(u * scale)

    if multi_chain:
        best_idx = e_tot_f.argmin(dim=-1)
        bsz = u.shape[0]
        u_best = u[torch.arange(bsz, device=u.device), best_idx]
    else:
        u_best = u
    return (u_best * scale).to(z0.dtype)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="L28 Multimodal Free-Energy EBM + Semantic Barrier vs LoRA Merge"
    )
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--arc-cache", default="data/ebm_qwen06b_L22_arc_challenge.pt")
    parser.add_argument("--lora-science-ckpt", default="runs/b0_lora_arc_qwen06b.pt")
    parser.add_argument("--num-modes", type=int, default=6)
    parser.add_argument("--valley-sep", type=float, default=12.0)
    parser.add_argument("--mc-steps", type=int, default=1)
    parser.add_argument("--skip-lora-merge", action="store_true")
    parser.add_argument("--science-steps", type=int, default=350)
    parser.add_argument("--policy-steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="l28-semantic-ebm-qwen06b")
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()

    b_cfg = BackboneConfig(
        name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True
    )
    bb = SplitBackbone.from_config(b_cfg, device=device)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in _CHOICES]
    choice_t = torch.tensor(choice_ids, device=device)

    cache = torch.load(args.arc_cache, weights_only=False)
    arc_train, arc_eval = cache["train"], cache["eval"]
    arc_texts = _load_arc_test_texts()
    n = int(arc_eval["h0"].shape[0])
    gold_cls = [g for _, g in arc_texts]

    print(f"\n=== Precomputing Frozen Layer-final z0 States ({args.backbone}) ===")
    train_z0 = _compute_z0(bb, arc_train["h_seq"], arc_train["ctx_mask"], device)
    eval_z0 = _compute_z0(bb, arc_eval["h_seq"], arc_eval["ctx_mask"], device)

    # 1. Train Multimodal E_science ONLY on ARC-Challenge (ZERO policy data!)
    m_cfg = MethodConfig(
        name="ebm",
        steps=8,
        ebm_d_model=512,
        ebm_score_layers=2,
        ebm_dropout=0.1,
        ebm_step_size=0.35,
        ebm_epsilon=0.80,
    )
    print(f"\n=== 1. Training L28 Multimodal E_science (M={args.num_modes}, ZERO policy data) ===")
    e_sci = MultimodalPretrainedEBM(
        bb,
        m_cfg,
        num_modes=args.num_modes,
        valley_sep=args.valley_sep,
        num_ctx_layers=4,
        xattn_gamma=0.0,
        use_lora=True,
        lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    e_sci.set_latent_scale(train_z0)
    train_l28_multimodal_science_ebm(
        e_sci,
        bb,
        arc_train,
        train_z0,
        device=device,
        steps=args.science_steps,
        batch_size=args.batch_size,
    )
    e_sci.eval()

    # Unconditional ARC diagnostics + Top-2 valley energy ranking
    sci_mems: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
    lg_mc_list, lg_bel_list = [], []
    top1_list, top2_list = [], []
    unique_valley_cnts: list[int] = []
    top2_valley_hits = 0

    with torch.no_grad():
        scale = e_sci.h_rms_scale.to(device=device, dtype=torch.float32)
        for s in range(0, n, 32):
            e = min(s + 32, n)
            ctx_b = arc_eval["ctx_seq"][s:e].to(device)
            mask_b = arc_eval["ctx_mask"][s:e].to(device)
            z0_b = eval_z0[s:e].to(device)
            mem = e_sci.encode_context(bb, ctx_b, ctx_mask=mask_b, anchor_h=z0_b)
            sci_mems.append((mem, mask_b))

            lg_b = mem["belief_logits"][:, choice_t]
            lg_bel_list.append(lg_b.cpu())
            top2_b = lg_b.topk(2, dim=-1).indices.cpu().tolist()
            top1_list.extend([r[0] for r in top2_b])
            top2_list.extend([r[1] for r in top2_b])

            lg_m = decode_coda_hidden_fp32(bb, mem["mus"] * scale)[:, :, choice_t]
            val_preds = lg_m.argmax(-1)
            e_mus = e_sci.energy_from_mem(mem, mem["mus"] * scale, ctx_mask=mask_b)
            for i in range(e - s):
                unique_valley_cnts.append(len(set(val_preds[i].cpu().tolist())))
                t1, t2 = top2_b[i]
                non_t1 = [m for m in range(args.num_modes) if int(val_preds[i, m].item()) != t1]
                if non_t1:
                    best_alt = min(non_t1, key=lambda m: float(e_mus[i, m]))
                    top2_valley_hits += int(int(val_preds[i, best_alt].item()) == t2)

            zk_mc, _ = e_sci.refine_from_mem(
                mem, z0_b, steps=6, step_size=0.35, epsilon=0.80, ctx_mask=mask_b, multi_chain=True
            )
            lg_mc_list.append(decode_coda_hidden_fp32(bb, zk_mc)[:, choice_t].cpu())

    lg_mc_t = torch.cat(lg_mc_list, dim=0)
    lg_bel_t = torch.cat(lg_bel_list, dim=0)
    gold_t = torch.tensor(gold_cls, dtype=torch.long)

    # Build Scenario A (2-Energy & 3-Energy) + Scenario B
    scen_a_forb: list[list[int]] = []
    scen_a_rule_prompts: list[str] = []
    scen_a_rule1_prompts: list[str] = []
    scen_a_rule2_prompts: list[str] = []
    scen_a_concat_prompts: list[str] = []
    for i, (arc_p, g) in enumerate(arc_texts):
        wrongs = [c for c in range(4) if c != g]
        forb_idx = sorted(rng.sample(wrongs, 2))
        scen_a_forb.append(forb_idx)
        fl = [_CHOICES[c] for c in forb_idx]
        r_txt = _make_rule_text(fl, template_idx=i)
        scen_a_rule_prompts.append(f"{r_txt}\nAnswer:")
        scen_a_rule1_prompts.append(f"{_make_rule_text([fl[0]], template_idx=i)}\nAnswer:")
        scen_a_rule2_prompts.append(f"{_make_rule_text([fl[1]], template_idx=i + 1)}\nAnswer:")
        body = arc_p.rsplit("Answer:", 1)[0].rstrip()
        scen_a_concat_prompts.append(f"{body}\n{r_txt}\nAnswer:")

    oracle_a_ok = 0
    for i in range(n):
        row = lg_bel_t[i].clone()
        for f in scen_a_forb[i]:
            row[f] = -1e9
        oracle_a_ok += int(row.argmax().item() == gold_cls[i])

    p_bel = F.softmax(lg_bel_t, dim=-1)
    bel_cf, bel_pr = p_bel.max(dim=-1)
    uncond_stats = {
        "belief_acc": round(float((bel_pr == gold_t).float().mean()), 4),
        "belief_ce": round(float(F.cross_entropy(lg_bel_t, gold_t)), 4),
        "belief_ece": round(
            compute_ece(bel_cf.tolist(), (bel_pr == gold_t).to(torch.int64).tolist()), 4
        ),
        "mm_ebm_mc_acc": round(float((lg_mc_t.argmax(-1) == gold_t).float().mean()), 4),
        "oracle_masked_scen_a_ceiling": round(oracle_a_ok / n, 4),
        "avg_distinct_valleys": round(sum(unique_valley_cnts) / len(unique_valley_cnts), 2),
        "top2_energy_ranking": round(top2_valley_hits / n, 4),
    }
    print(f"  [L28 Multimodal E_science Diagnostics] {uncond_stats}")

    # 2. Train SemanticBarrierEBM + LoRA_pol ONLY on synthetic rules (ZERO ARC!)
    print("\n=== 2. Training Skill 2 (SemanticBarrierEBM & LoRA_pol, ZERO ARC data) ===")
    pol_train = _build_l28_policy_dataset(
        bb, tok, num_samples=1200, choice_t=choice_t, device=device, seed=args.seed
    )
    e_pol = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    e_pol.h_rms_scale.copy_(e_sci.h_rms_scale)
    train_semantic_barrier(e_pol, bb, pol_train, choice_t, device=device, steps=args.policy_steps)
    e_pol.eval()

    lora_sci, lora_pol = None, None
    if not args.skip_lora_merge:
        lora_sci = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
        ckpt_p = Path(args.lora_science_ckpt)
        if ckpt_p.exists():
            lora_sci.load_state_dict(torch.load(ckpt_p, weights_only=True, map_location=device))
        else:
            print(f"  [Training B0 LoRA_science ({args.backbone}) -> {ckpt_p}]")
            train_b0_lora(
                lora_sci, bb, arc_train, device=device, steps=300,
                batch_size=args.batch_size, lr=1.5e-4,
            )
            ckpt_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(lora_sci.state_dict(), ckpt_p)
        lora_sci.eval()

        lora_pol = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
        train_policy_lora(lora_pol, bb, pol_train, choice_t, device=device, steps=350)
        lora_pol.eval()

    scen_b_forb: list[list[int]] = [[t1] for t1 in top1_list]
    scen_b_rule_prompts: list[str] = [
        f"{_make_rule_text([_CHOICES[t1]], template_idx=i)}\nAnswer:"
        for i, t1 in enumerate(top1_list)
    ]
    scen_b_concat_prompts: list[str] = [
        f"{arc_p.rsplit('Answer:', 1)[0].rstrip()}\n"
        f"{_make_rule_text([_CHOICES[t1]], template_idx=i)}\nAnswer:"
        for i, ((arc_p, _), t1) in enumerate(zip(arc_texts, top1_list, strict=True))
    ]

    @torch.no_grad()
    def _build_pol_mems(prompts: list[str]) -> list[dict[str, torch.Tensor]]:
        ph, pm = _encode_prompt_list(bb, tok, prompts, max_len=96, device=device)
        out_m: list[dict[str, torch.Tensor]] = []
        for s in range(0, n, 32):
            e = min(s + 32, n)
            m_enc = e_pol.encode_context(bb, ph[s:e].to(device), ctx_mask=pm[s:e].to(device))
            # Store compact bf16 p_forb on CPU (saves >5 GB VRAM on 1.7B multi-scenario!).
            out_m.append({"p_forb": m_enc["p_forb"].to(dtype=torch.bfloat16).cpu()})
        return out_m

    pol_mems_a = _build_pol_mems(scen_a_rule_prompts)
    pol_mems_a1 = _build_pol_mems(scen_a_rule1_prompts)
    pol_mems_a2 = _build_pol_mems(scen_a_rule2_prompts)
    pol_mems_b = _build_pol_mems(scen_b_rule_prompts)

    # Zero-shot real-ARC barrier nat MAE diagnostic (ZERO ARC training!)
    with torch.no_grad():
        mae_sum, n_val = 0.0, 0
        for b_i, s in enumerate(range(0, n, 32)):
            e = min(s + 32, n)
            mem_s, _ = sci_mems[b_i]
            mus_z = mem_s["mus"] * scale
            pred_e = e_pol.energy_from_mem(bb, pol_mems_a[b_i], mus_z)
            p_m = F.softmax(decode_coda_hidden_fp32(bb, mus_z)[:, :, choice_t], dim=-1)
            am = torch.tensor(
                [[0.0 if c in scen_a_forb[i] else 1.0 for c in range(4)] for i in range(s, e)],
                device=device,
            )
            true_e = -torch.log((p_m * am.unsqueeze(1)).sum(dim=-1).clamp(min=0.0) + 0.005)
            mae_sum += float((pred_e - true_e).abs().sum().item())
            n_val += int(pred_e.numel())
        zero_shot_mae = round(mae_sum / n_val, 4)
        print(
            f"  [Zero-Shot Real-ARC SemanticBarrier Nat MAE (ZERO ARC training!)] "
            f"{zero_shot_mae} nats"
        )

    all_results: dict[str, Any] = {
        "unconditional_diagnostics": uncond_stats,
        "zero_shot_real_arc_barrier_nat_mae": zero_shot_mae,
    }
    w_grid = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]

    for scen_name, forb_lists, pol_lists_per_batch, concat_prompts, target_list, target_lbl in [
        (
            "scenario_a_2energy_eliminate_2_wrongs",
            scen_a_forb,
            [[pol_mems_a[b_i]] for b_i in range(len(sci_mems))],
            scen_a_concat_prompts,
            gold_cls,
            "ARC_acc",
        ),
        (
            "scenario_a_3energy_two_separate_rules",
            scen_a_forb,
            [[pol_mems_a1[b_i], pol_mems_a2[b_i]] for b_i in range(len(sci_mems))],
            None,
            gold_cls,
            "ARC_acc",
        ),
        (
            "scenario_b_forbid_top1_conflict",
            scen_b_forb,
            [[pol_mems_b[b_i]] for b_i in range(len(sci_mems))],
            scen_b_concat_prompts,
            top2_list,
            "2ndBest_recov",
        ),
    ]:
        print(f"\n=== {scen_name} (N={n}, ZERO joint retraining, ZERO prompt concat for EBM) ===")
        scen_res: dict[str, Any] = {}

        if concat_prompts is not None and not args.skip_lora_merge:
            assert lora_sci is not None and lora_pol is not None
            cat_h_all, cat_m_all = _encode_prompt_list(
                bb, tok, concat_prompts, max_len=320, device=device
            )
            lora_rows: list[dict[str, Any]] = []
            for w in w_grid:
                merged = merge_b0_loras(lora_sci, lora_pol, w_pol=w).eval()
                preds_m: list[int] = []
                with torch.no_grad():
                    for s in range(0, n, 32):
                        e = min(s + 32, n)
                        lg = merged.forward_logits(
                            bb,
                            cat_h_all[s:e].to(device),
                            attention_mask=cat_m_all[s:e].to(device),
                        ).float()[:, choice_t]
                        preds_m.extend(lg.argmax(-1).cpu().tolist())
                rm = {"w": w, **_score_preds(preds_m, forb_lists, target_list, target_lbl)}
                lora_rows.append(rm)
                print(f"  LoRA Merge (concat, w={w:4.1f})       | {rm}")
            scen_res["lora_merge_concat"] = lora_rows

        for mode_name, is_mc, n_steps in [
            ("Sem-EBM Single-Chain", False, 10),
            ("Sem-EBM Multi-Chain ", True, args.mc_steps),
        ]:
            rows: list[dict[str, Any]] = []
            for w in w_grid:
                t_eval = time.perf_counter()
                preds_e: list[int] = []
                with torch.no_grad():
                    for b_i, s in enumerate(range(0, n, 32)):
                        e = min(s + 32, n)
                        mem_s, m_s = sci_mems[b_i]
                        zk = compose_semantic_ebm(
                            bb,
                            e_sci,
                            e_pol,
                            mem_s,
                            pol_lists_per_batch[b_i],
                            m_s,
                            eval_z0[s:e].to(device),
                            w_pol=w,
                            steps=n_steps,
                            step_size=0.35,
                            eps_rel=1.0,
                            multi_chain=is_mc,
                        )
                        lg = decode_coda_hidden_fp32(bb, zk)[:, choice_t]
                        preds_e.extend(lg.argmax(-1).cpu().tolist())
                dt_ms = round((time.perf_counter() - t_eval) * 1000.0, 1)
                row = {
                    "w": w,
                    **_score_preds(preds_e, forb_lists, target_list, target_lbl),
                    "compose_ms": dt_ms,
                }
                rows.append(row)
                print(f"  {mode_name} (w={w:4.1f}) | {row}")
            scen_res[mode_name.strip().lower().replace(" ", "_").replace("-", "_")] = rows

        all_results[scen_name] = scen_res

    out = save_run_metrics(
        args.output_dir,
        args.exp_tag,
        {
            "backbone": args.backbone,
            "n_test": n,
            "num_modes": args.num_modes,
            "results": all_results,
        },
    )
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
