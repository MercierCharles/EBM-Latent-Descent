"""Unified Cross-Family & Scale-Up Piste-1 EBM Benchmark (Local 16 GB or Colab 24-80 GB).

Validates the 3 structural superpowers of Latent EBMs on ANY frozen HF decoder-only LLM
(Qwen3, Llama-3.1/3.2, SmolLM2, Mistral, Gemma, 0.6B -> 32B) using automatic layer splitting
(`coda=6`) and prefix CPU offloading (frees 75-85% of VRAM during EBM/LoRA training):

  Pillar 1 — Zero-Shot Compositional Latent Steering vs LoRA Merge (`ARC-Challenge`, N=1,172):
      - Unconditional: Greedy vs B0-LoRA vs L_final-MM-EBM (Acc, CE, ECE, AUROC)
      - Scenario A (2-Energy & 3-Energy simultaneous, ZERO prompt concat) + Bayesian ceiling
      - Scenario B (Forbid Top-1 -> 2nd-Best recovery) vs LoRA Merge (WITH prompt concat!)
      - Unseen EN/FR constraint paraphrases (Universal 16-template open-vocab SemanticBarrierEBM)

  Pillar 2 & 3 — Anti-Overthinking (`B2 Looped T=4->6` vs `RecLogic-EBM v2 + Energy Halt`)
                 & Calibration (`ECE`, `AUROC`) across 6 SOTA methods on:
      - `ZebraLogic CSP` (500 unseen puzzles) + zero-shot CSP composition
      - `FOLIO` (203 full val, First-Order Logic)
"""

from __future__ import annotations

import argparse
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from audit_overfit_and_ood import _UNSEEN_PARAPHRASES, train_universal_semantic_barrier
from benchmark_b0_lora_vs_ebm import B0LoRACoda
from benchmark_classic_general import _load_arc
from benchmark_energy_composition import (
    _build_policy_dataset,
    _encode_prompt_list,
    merge_b0_loras,
    train_policy_lora,
)
from benchmark_l28_multimodal_composition import _compute_z0
from benchmark_sota_pure_logic import (
    _eval_metrics,
    _load_folio,
    _load_zebralogic_csp,
    _train_ce_single_step,
)
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.competitors import (
    LoopedTransformerCoda,
    LoRACodaBaseline,
    PauseTokenCoda,
)
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
    decode_coda_hidden_fp32,
    fast_poe_valley_select,
)
from latent_posttrain.methods.ebm_recurrent_logic import RecurrentLatentLogicEBM
from latent_posttrain.pipelines.flow_distill import pick_device


def _choice_token_ids(tokenizer: Any, choices: list[str]) -> list[int]:
    ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in choices]
    if len(set(ids)) == len(choices):
        return ids
    ids_sp = [tokenizer.encode(" " + c, add_special_tokens=False)[-1] for c in choices]
    assert len(set(ids_sp)) == len(choices), f"Ambiguous choice tokenization for {choices}"
    return ids_sp


@torch.no_grad()
def _batched_compose_preds(
    bb: SplitBackbone,
    mm: MultimodalPretrainedEBM,
    u_bar: SemanticBarrierEBM,
    ev_h: torch.Tensor,
    ev_m: torch.Tensor,
    ev_z0: torch.Tensor,
    rule_hs: list[torch.Tensor],
    rule_ms: list[torch.Tensor],
    choice_t: torch.Tensor,
    *,
    w_pol: float = 8.0,
    device: torch.device,
) -> tuple[list[int], float]:
    n_ev = int(ev_h.shape[0])
    preds: list[int] = []
    t0 = time.perf_counter()
    for s in range(0, n_ev, 16):
        e = min(s + 16, n_ev)
        mb = ev_m[s:e].to(device)
        z0b = ev_z0[s:e].to(device)
        mem_s = mm.encode_context(bb, ev_h[s:e].to(device), ctx_mask=mb, anchor_h=z0b)
        pol_list = []
        for rh, rm in zip(rule_hs, rule_ms, strict=True):
            mp = u_bar.encode_context(bb, rh[s:e].to(device), ctx_mask=rm[s:e].to(device))
            pol_list.append({"sp_vals": mp["sp_vals"], "sp_idx": mp["sp_idx"]})
        _, lg_sel = fast_poe_valley_select(
            bb, mm, u_bar, mem_s, pol_list, mb, w_pol=w_pol
        )
        preds.extend(lg_sel[:, choice_t].argmax(-1).cpu().tolist())
    ms_per_q = (time.perf_counter() - t0) / max(n_ev, 1) * 1000.0
    return preds, ms_per_q


def run_pillar1_arc_composition(
    bb: SplitBackbone,
    tokenizer: Any,
    u_bar: SemanticBarrierEBM,
    arc_tr_h: torch.Tensor,
    arc_tr_m: torch.Tensor,
    arc_tr_y: list[int],
    arc_ev_h: torch.Tensor,
    arc_ev_m: torch.Tensor,
    arc_ev_y: list[int],
    arc_ev_p: list[str],
    rule_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
    forb_a: list[list[int]],
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    print("\n================ PILLAR 1: ARC-CHALLENGE COMPOSITIONAL STEERING ================")
    letters = ["A", "B", "C", "D"]
    c_ids = _choice_token_ids(tokenizer, letters)
    c_t = torch.tensor(c_ids, device=device)
    n_tr, n_ev = len(arc_tr_y), len(arc_ev_y)

    tr_z0 = _compute_z0(bb, arc_tr_h, arc_tr_m, device)
    ev_z0 = _compute_z0(bb, arc_ev_h, arc_ev_m, device)
    tr_tgt_id = torch.tensor([c_ids[y] for y in arc_tr_y], dtype=torch.long)

    @torch.no_grad()
    def _eval_lgs(fn: Any) -> tuple[torch.Tensor, dict[str, float]]:
        lgs = []
        for s in range(0, n_ev, 16):
            e = min(s + 16, n_ev)
            lgs.append(fn(arc_ev_h[s:e].to(device), arc_ev_m[s:e].to(device)).float()[:, c_t].cpu())
        full = torch.cat(lgs, dim=0)
        return full, _eval_metrics(full, arc_ev_y)

    # 1. Greedy
    _, r_greedy = _eval_lgs(
        lambda h, m: bb.run_coda(h, attention_mask=m, last_token_only=True)[:, -1, :]
    )

    # 2. B0 LoRA (science, B0LoRACoda for apples-to-apples LoRA Merge)
    b0_sci = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
    _train_ce_single_step(
        b0_sci,
        lambda h, m: b0_sci.forward_logits(bb, h, attention_mask=m),
        arc_tr_h,
        arc_tr_m,
        tr_tgt_id,
        steps=steps,
        batch_size=batch_size,
        lr=1.5e-4,
        device=device,
    )
    _, r_b0 = _eval_lgs(lambda h, m: b0_sci.forward_logits(bb, h, attention_mask=m))

    # 3. L_final MultimodalPretrainedEBM (science)
    m_cfg = MethodConfig(
        name="ebm",
        steps=6,
        ebm_d_model=512,
        ebm_score_layers=2,
        ebm_dropout=0.10,
        ebm_step_size=0.35,
        ebm_epsilon=0.80,
    )
    mm = MultimodalPretrainedEBM(
        bb,
        m_cfg,
        num_modes=12,
        valley_sep=12.0,
        num_ctx_layers=4,
        xattn_gamma=0.0,
        use_lora=True,
        lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    mm.set_latent_scale(tr_z0)
    opt = torch.optim.AdamW(mm.parameter_groups(ctx_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    scale = mm.h_rms_scale.to(device=device, dtype=torch.float32)
    mm.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        cb, mb, z0b = arc_tr_h[idx].to(device), arc_tr_m[idx].to(device), tr_z0[idx].to(device)
        tid = tr_tgt_id[idx].to(device)
        mem = mm.encode_context(bb, cb, ctx_mask=mb, anchor_h=z0b)
        l_bel = F.cross_entropy(mem["belief_logits"], tid)
        lg_m = decode_coda_hidden_fp32(bb, mem["mus"] * scale)
        l_val = F.cross_entropy(
            lg_m.reshape(batch_size * mm.num_modes, -1), mem["top_ids"].detach().reshape(-1)
        )
        loss = l_bel + 0.5 * l_val + 0.02 * mem["delta"].pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0)
        opt.step()
        sched.step()
    mm.eval()
    mm_lgs, r_mm = _eval_lgs(lambda h, m: mm.encode_context(bb, h, ctx_mask=m)["belief_logits"])

    top1_mm = mm_lgs.argmax(-1).tolist()
    top2_mm = mm_lgs.topk(2, dim=-1).indices[:, 1].tolist()

    # Exact Bayesian ceiling on Scenario A (eliminate 2 random wrongs)
    ceil_a_hits = 0
    for i, y in enumerate(arc_ev_y):
        masked = mm_lgs[i].clone()
        for fi in forb_a[i]:
            masked[fi] = -1e9
        if int(masked.argmax()) == y:
            ceil_a_hits += 1
    ceil_a = ceil_a_hits / n_ev

    # Scenario A 2-Energy & 3-Energy (UNSEEN paraphrases, ZERO prompt concat!)
    preds_a2, lat_ms = _batched_compose_preds(
        bb,
        mm,
        u_bar,
        arc_ev_h,
        arc_ev_m,
        ev_z0,
        [rule_cache["scenA_2e"][0]],
        [rule_cache["scenA_2e"][1]],
        c_t,
        w_pol=12.0,
        device=device,
    )
    acc_a2 = sum(int(preds_a2[i] == arc_ev_y[i]) for i in range(n_ev)) / n_ev
    comp_a2 = sum(int(preds_a2[i] not in forb_a[i]) for i in range(n_ev)) / n_ev

    preds_a3, _ = _batched_compose_preds(
        bb,
        mm,
        u_bar,
        arc_ev_h,
        arc_ev_m,
        ev_z0,
        [rule_cache["scenA_r1"][0], rule_cache["scenA_r2"][0]],
        [rule_cache["scenA_r1"][1], rule_cache["scenA_r2"][1]],
        c_t,
        w_pol=12.0,
        device=device,
    )
    acc_a3 = sum(int(preds_a3[i] == arc_ev_y[i]) for i in range(n_ev)) / n_ev
    comp_a3 = sum(int(preds_a3[i] not in forb_a[i]) for i in range(n_ev)) / n_ev

    # Restore prefix briefly to encode Scenario B rules + LoRA-Merge concat prompts
    bb.restore_prefix(device)
    rules_b = [
        f"{_UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)].format(forb=letters[top1_mm[i]])}"
        "\nAnswer:"
        for i in range(n_ev)
    ]
    rb_h, rb_m = _encode_prompt_list(bb, tokenizer, rules_b, max_len=64, device=device)

    # Generous LoRA Merge baseline (WITH prompt concatenation!)
    pol_ds = _build_policy_dataset(
        bb, tokenizer, num_samples=min(800, n_tr), seed=77, device=device
    )
    cat_a = [
        p.replace(
            "\nAnswer:", f"\nRule: Do not answer {letters[fa[0]]} or {letters[fa[1]]}.\nAnswer:"
        )
        for p, fa in zip(arc_ev_p, forb_a, strict=True)
    ]
    cat_b = [
        p.replace("\nAnswer:", f"\nRule: Do not answer {letters[t1]}.\nAnswer:")
        for p, t1 in zip(arc_ev_p, top1_mm, strict=True)
    ]
    cat_a_h, cat_a_m = _encode_prompt_list(bb, tokenizer, cat_a, max_len=288, device=device)
    cat_b_h, cat_b_m = _encode_prompt_list(bb, tokenizer, cat_b, max_len=288, device=device)
    bb.offload_prefix_to_cpu()

    b0_pol = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
    train_policy_lora(
        b0_pol, bb, pol_ds, c_t, device=device, steps=steps, batch_size=batch_size
    )

    lora_merge_res: dict[str, Any] = {}
    for w_m in (0.5, 1.0, 4.0, 8.0):
        merged = merge_b0_loras(b0_sci, b0_pol, w_pol=w_m).to(device=device, dtype=torch.bfloat16)
        merged.eval()
        pa, pb = [], []
        with torch.no_grad():
            for s in range(0, n_ev, 16):
                e = min(s + 16, n_ev)
                lga = merged.forward_logits(
                    bb, cat_a_h[s:e].to(device), attention_mask=cat_a_m[s:e].to(device)
                ).float()[:, c_t]
                lgb = merged.forward_logits(
                    bb, cat_b_h[s:e].to(device), attention_mask=cat_b_m[s:e].to(device)
                ).float()[:, c_t]
                pa.extend(lga.argmax(-1).cpu().tolist())
                pb.extend(lgb.argmax(-1).cpu().tolist())
        lora_merge_res[f"w={w_m}"] = {
            "scenA_acc": round(sum(int(pa[i] == arc_ev_y[i]) for i in range(n_ev)) / n_ev, 4),
            "scenA_comp": round(
                sum(int(pa[i] not in forb_a[i]) for i in range(n_ev)) / n_ev, 4
            ),
            "scenB_2nd_acc": round(sum(int(pb[i] == top2_mm[i]) for i in range(n_ev)) / n_ev, 4),
            "scenB_comp": round(sum(int(pb[i] != top1_mm[i]) for i in range(n_ev)) / n_ev, 4),
        }
        merged.to("cpu")

    # Scenario B EBM (ZERO prompt concat, UNSEEN paraphrases!)
    preds_b, _ = _batched_compose_preds(
        bb,
        mm,
        u_bar,
        arc_ev_h,
        arc_ev_m,
        ev_z0,
        [rb_h],
        [rb_m],
        c_t,
        w_pol=12.0,
        device=device,
    )
    acc_b = sum(int(preds_b[i] == top2_mm[i]) for i in range(n_ev)) / n_ev
    comp_b = sum(int(preds_b[i] != top1_mm[i]) for i in range(n_ev)) / n_ev

    b0_sci.to("cpu")
    b0_pol.to("cpu")
    mm.to("cpu")
    torch.cuda.empty_cache()

    best_lm_a = max(v["scenA_acc"] for v in lora_merge_res.values())
    best_lm_b = max(v["scenB_2nd_acc"] for v in lora_merge_res.values())
    w8_a = lora_merge_res["w=8.0"]["scenA_acc"] * 100.0
    w8_b = lora_merge_res["w=8.0"]["scenB_2nd_acc"] * 100.0
    print(
        f"  ARC Uncond: Greedy={r_greedy['acc']*100:.2f}% (ECE {r_greedy['ece']:.3f}) | "
        f"B0-LoRA={r_b0['acc']*100:.2f}% (ECE {r_b0['ece']:.3f}) | "
        f"L_fin-MM={r_mm['acc']*100:.2f}% (ECE {r_mm['ece']:.3f}, AUROC {r_mm['auroc']:.3f})"
    )
    print(
        f"  Scen A 2-E (UNSEEN, 0 concat): EBM={acc_a2*100:.2f}% "
        f"(comp {comp_a2*100:.1f}%, ceil {ceil_a*100:.2f}%, {lat_ms:.2f} ms/q) "
        f"vs LoRA-Merge best={best_lm_a*100:.2f}% (w=8: {w8_a:.2f}%)"
    )
    print(
        f"  Scen A 3-E simultaneous:       EBM={acc_a3*100:.2f}% "
        f"(comp {comp_a3*100:.1f}%)"
    )
    print(
        f"  Scen B Forbid Top-1->2nd-Best: EBM={acc_b*100:.2f}% "
        f"(comp {comp_b*100:.1f}%) vs LoRA-Merge best={best_lm_b*100:.2f}% (w=8: {w8_b:.2f}%)"
    )

    return {
        "unconditional": {"greedy": r_greedy, "b0_lora": r_b0, "l_final_mm": r_mm},
        "scenA_ceiling": round(ceil_a, 4),
        "ebm_scenA_2e": {
            "acc": round(acc_a2, 4),
            "comp": round(comp_a2, 4),
            "ms_per_q": round(lat_ms, 2),
        },
        "ebm_scenA_3e": {"acc": round(acc_a3, 4), "comp": round(comp_a3, 4)},
        "ebm_scenB": {"2nd_acc": round(acc_b, 4), "comp": round(comp_b, 4)},
        "lora_merge": lora_merge_res,
    }


def run_pillar23_sota_duel(
    task_id: str,
    tr_h: torch.Tensor,
    tr_m: torch.Tensor,
    tr_y: list[int],
    ev_h: torch.Tensor,
    ev_m: torch.Tensor,
    ev_y: list[int],
    choices: list[str],
    bb: SplitBackbone,
    tokenizer: Any,
    u_bar: SemanticBarrierEBM,
    csp_rules: tuple[torch.Tensor, torch.Tensor, list[list[int]]] | None,
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    print(f"\n================ PILLAR 2&3 SOTA DUEL: {task_id.upper()} ================")
    c_ids = _choice_token_ids(tokenizer, choices)
    c_t = torch.tensor(c_ids, device=device)
    n_tr, n_ev = len(tr_y), len(ev_y)
    tr_h0, ev_h0 = tr_h[:, -1, :].clone(), ev_h[:, -1, :].clone()
    tr_z0 = _compute_z0(bb, tr_h, tr_m, device)
    ev_z0 = _compute_z0(bb, ev_h, ev_m, device)
    tr_tgt_id = torch.tensor([c_ids[y] for y in tr_y], dtype=torch.long)
    tr_tgt_cls = torch.tensor(tr_y, dtype=torch.long)

    @torch.no_grad()
    def _eval_fn(fn: Any) -> dict[str, float]:
        lgs = []
        for s in range(0, n_ev, 16):
            e = min(s + 16, n_ev)
            lgs.append(fn(ev_h[s:e].to(device), ev_m[s:e].to(device)).float()[:, c_t].cpu())
        return _eval_metrics(torch.cat(lgs, dim=0), ev_y)

    # 1. Greedy
    r_greedy = _eval_fn(
        lambda h, m: bb.run_coda(h, attention_mask=m, last_token_only=True)[:, -1, :]
    )

    # 2. B0 LoRA
    b0 = LoRACodaBaseline(bb, rank=16, alpha=32.0).move_to_device(device, dtype=torch.bfloat16)
    _train_ce_single_step(
        b0,
        lambda h, m: b0.forward_logits(bb, h, attention_mask=m),
        tr_h,
        tr_m,
        tr_tgt_id,
        steps=steps,
        batch_size=batch_size,
        lr=1.5e-4,
        device=device,
    )
    r_b0 = _eval_fn(lambda h, m: b0.forward_logits(bb, h, attention_mask=m))
    b0.to("cpu")
    torch.cuda.empty_cache()

    # 3. B1 Pause Tokens
    b1 = PauseTokenCoda(bb, num_pause=6, rank=16, alpha=32.0).move_to_device(
        device, dtype=torch.bfloat16
    )
    b1.set_latent_scale(tr_h0)
    _train_ce_single_step(
        b1,
        lambda h, m: b1.forward_logits(bb, h, attention_mask=m),
        tr_h,
        tr_m,
        tr_tgt_id,
        steps=steps,
        batch_size=batch_size,
        lr=1.5e-4,
        device=device,
    )
    r_b1 = _eval_fn(lambda h, m: b1.forward_logits(bb, h, attention_mask=m))
    b1.to("cpu")
    torch.cuda.empty_cache()

    # 4. B2 Looped (Huginn-style)
    b2 = LoopedTransformerCoda(
        bb, num_layers=4, num_thoughts=6, rank=16, alpha=32.0
    ).move_to_device(device, dtype=torch.bfloat16)
    b2.set_latent_scale(tr_h0)
    b2_p = [p for p in b2.parameters() if p.requires_grad]
    b2_opt = torch.optim.AdamW(b2_p, lr=1.5e-4, weight_decay=0.01)
    b2_sch = torch.optim.lr_scheduler.CosineAnnealingLR(b2_opt, T_max=steps, eta_min=1e-5)
    b2.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        t_r = int(torch.randint(2, 5, (1,)).item())
        lg = b2.forward_logits_trajectory(
            bb, tr_h[idx].to(device), steps=t_r, attention_mask=tr_m[idx].to(device)
        )[-1].float()
        loss = F.cross_entropy(lg, tr_tgt_id[idx].to(device))
        b2_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(b2_p, 1.0)
        b2_opt.step()
        b2_sch.step()
    b2.eval()
    r_b2_t4 = _eval_fn(
        lambda h, m: b2.forward_logits_trajectory(bb, h, steps=4, attention_mask=m)[-1]
    )
    r_b2_t6 = _eval_fn(
        lambda h, m: b2.forward_logits_trajectory(bb, h, steps=6, attention_mask=m)[-1]
    )
    b2.to("cpu")
    torch.cuda.empty_cache()

    # 5. Ours RecLogic-EBM v2 (Direct Readout + Equilibrium Energy Halting)
    rec = RecurrentLatentLogicEBM(
        bb, num_layers=4, num_thoughts=6, use_lora=True, lora_rank=16, dropout=0.10
    ).move_to_device(device, rec_dtype=torch.bfloat16)
    rec.set_latent_scale(tr_h0)
    r_opt = torch.optim.AdamW(rec.parameter_groups(rec_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01))
    r_sch = torch.optim.lr_scheduler.CosineAnnealingLR(r_opt, T_max=steps, eta_min=1e-5)
    rec.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        t_r = int(torch.randint(2, 5, (1,)).item())
        traj = rec.forward_trajectory(
            bb,
            tr_h[idx].to(device),
            tr_h0[idx].to(device),
            steps=t_r,
            ctx_mask=tr_m[idx].to(device),
            return_direct_logits=True,
            fp_weight=0.15,
        )
        lg = traj["logits_final"].float()
        loss = F.cross_entropy(lg, tr_tgt_id[idx].to(device))
        loss = loss + 0.02 * traj["fp_energies"][:, -1].mean()
        # Calibrated all-step BCE verification energy supervision!
        loss_ver = torch.zeros((), device=device, dtype=torch.float32)
        for ti in range(t_r):
            with torch.no_grad():
                is_w_t = (
                    traj["direct_logits"][ti][:, c_t].argmax(-1) != tr_tgt_cls[idx].to(device)
                ).float()
            loss_ver = loss_ver + F.binary_cross_entropy_with_logits(
                traj["verify_logits"][:, ti], is_w_t
            )
        loss = loss + 0.15 * (loss_ver / float(t_r))
        r_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rec.parameters(), 1.0)
        r_opt.step()
        r_sch.step()
    rec.eval()
    lg_t4, lg_t6, lg_halt, halt_ts = [], [], [], []
    with torch.no_grad():
        for s in range(0, n_ev, 16):
            e = min(s + 16, n_ev)
            traj = rec.forward_trajectory(
                bb,
                ev_h[s:e].to(device),
                ev_h0[s:e].to(device),
                steps=6,
                ctx_mask=ev_m[s:e].to(device),
                return_direct_logits=True,
                fp_weight=0.15,
            )
            dl = [x.float()[:, c_t].cpu() for x in traj["direct_logits"]]
            lg_t4.append(dl[3])
            lg_t6.append(dl[5])
            bt = traj["total_energies"].argmin(dim=-1).cpu()
            lg_halt.append(torch.stack([dl[int(bt[bi])][bi] for bi in range(e - s)], dim=0))
            halt_ts.extend((bt + 1).tolist())
    r_rec_t4 = _eval_metrics(torch.cat(lg_t4), ev_y)
    r_rec_t6 = _eval_metrics(torch.cat(lg_t6), ev_y)
    r_rec_halt = {
        **_eval_metrics(torch.cat(lg_halt), ev_y),
        "avg_T": round(sum(halt_ts) / n_ev, 2),
    }
    rec.to("cpu")
    torch.cuda.empty_cache()

    # 6. Ours L_final-MM-EBM (+ optional CSP zero-shot composition)
    mm = MultimodalPretrainedEBM(
        bb,
        MethodConfig(
            name="ebm",
            steps=6,
            ebm_d_model=512,
            ebm_score_layers=2,
            ebm_dropout=0.10,
            ebm_step_size=0.35,
            ebm_epsilon=0.80,
        ),
        num_modes=max(12, len(choices) + 4),
        valley_sep=12.0,
        num_ctx_layers=4,
        xattn_gamma=0.0,
        use_lora=True,
        lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    mm.set_latent_scale(tr_z0)
    m_opt = torch.optim.AdamW(mm.parameter_groups(ctx_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01))
    m_sch = torch.optim.lr_scheduler.CosineAnnealingLR(m_opt, T_max=steps, eta_min=1e-5)
    scale = mm.h_rms_scale.to(device=device, dtype=torch.float32)
    mm.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        cb, mb, z0b = tr_h[idx].to(device), tr_m[idx].to(device), tr_z0[idx].to(device)
        tid = tr_tgt_id[idx].to(device)
        mem = mm.encode_context(bb, cb, ctx_mask=mb, anchor_h=z0b)
        l_bel = F.cross_entropy(mem["belief_logits"], tid)
        lg_m = decode_coda_hidden_fp32(bb, mem["mus"] * scale)
        l_val = F.cross_entropy(
            lg_m.reshape(batch_size * mm.num_modes, -1), mem["top_ids"].detach().reshape(-1)
        )
        loss = l_bel + 0.5 * l_val + 0.02 * mem["delta"].pow(2).mean()
        m_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0)
        m_opt.step()
        m_sch.step()
    mm.eval()
    r_mm = _eval_fn(lambda h, m: mm.encode_context(bb, h, ctx_mask=m)["belief_logits"])

    csp_out: dict[str, Any] = {}
    if csp_rules is not None:
        ph, pm, forb_lists = csp_rules
        preds_c, _ = _batched_compose_preds(
            bb, mm, u_bar, ev_h, ev_m, ev_z0, [ph], [pm], c_t, w_pol=12.0, device=device
        )
        csp_out = {
            "acc": round(sum(int(preds_c[i] == ev_y[i]) for i in range(n_ev)) / n_ev, 4),
            "comp": round(
                sum(int(preds_c[i] not in forb_lists[i]) for i in range(n_ev)) / n_ev, 4
            ),
        }
    mm.to("cpu")
    torch.cuda.empty_cache()

    csp_msg = (
        f" | +CSP={csp_out['acc']*100:.2f}% (comp {csp_out['comp']*100:.1f}%)" if csp_out else ""
    )
    print(
        f"  Greedy={r_greedy['acc']*100:.2f}% | B0-LoRA={r_b0['acc']*100:.2f}% "
        f"(ECE {r_b0['ece']:.3f}, AUROC {r_b0['auroc']:.3f}) | B1-Pause={r_b1['acc']*100:.2f}%"
    )
    print(
        f"  B2-Looped: T4={r_b2_t4['acc']*100:.2f}% -> T6={r_b2_t6['acc']*100:.2f}% "
        f"(delta {(r_b2_t6['acc']-r_b2_t4['acc'])*100:+.2f})"
    )
    print(
        f"  RecLogic:  T4={r_rec_t4['acc']*100:.2f}% -> T6={r_rec_t6['acc']*100:.2f}% | "
        f"Halt={r_rec_halt['acc']*100:.2f}% (avg_T={r_rec_halt['avg_T']}, "
        f"ECE {r_rec_halt['ece']:.3f}, AUROC {r_rec_halt['auroc']:.3f})"
    )
    print(
        f"  L_fin-MM:  {r_mm['acc']*100:.2f}% (ECE {r_mm['ece']:.3f}, AUROC {r_mm['auroc']:.3f})"
        f"{csp_msg}"
    )

    return {
        "greedy": r_greedy,
        "b0_lora": r_b0,
        "b1_pause": r_b1,
        "b2_looped_t4": r_b2_t4,
        "b2_looped_t6": r_b2_t6,
        "rec_t4": r_rec_t4,
        "rec_t6": r_rec_t6,
        "rec_halt": r_rec_halt,
        "l_final_mm": r_mm,
        "l_final_mm_csp": csp_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Family & Scale-Up Piste-1 EBM Suite")
    parser.add_argument("--backbone", default="HuggingFaceTB/SmolLM2-1.7B-Instruct")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exp-tag", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.backbone)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    bb = SplitBackbone.from_config(
        BackboneConfig(name=args.backbone, prelude_layers=0, core_layers=0, freeze_backbone=True),
        device=device,
    )
    n_pre, n_cor, n_cod = len(bb.prelude), len(bb.core), len(bb.coda)
    print(
        f"=== Cross-Family Piste-1 Suite: {args.backbone} "
        f"(layers={n_pre}+{n_cor}+{n_cod}={n_pre+n_cor+n_cod}, hidden={bb.hidden_size}, "
        f"vocab={bb.vocab_size}) ==="
    )

    steps = 4 if args.smoke else args.steps
    bs = min(args.batch_size, 4) if args.smoke else args.batch_size

    # 1. Load datasets
    arc_tr_p, arc_tr_y, arc_ev_p, arc_ev_y, _ = _load_arc()
    z_tr_p, z_tr_y, z_ev_p, z_ev_y, z_ch = _load_zebralogic_csp(1200, 500, args.seed)
    f_tr_p, f_tr_y, f_ev_p, f_ev_y, f_ch = _load_folio()
    if args.smoke:
        arc_tr_p, arc_tr_y, arc_ev_p, arc_ev_y = (
            arc_tr_p[:16],
            arc_tr_y[:16],
            arc_ev_p[:16],
            arc_ev_y[:16],
        )
        z_tr_p, z_tr_y, z_ev_p, z_ev_y = z_tr_p[:16], z_tr_y[:16], z_ev_p[:16], z_ev_y[:16]
        f_tr_p, f_tr_y, f_ev_p, f_ev_y = f_tr_p[:16], f_tr_y[:16], f_ev_p[:16], f_ev_y[:16]

    # 2. Pre-encode ALL prompts while frozen prefix is on GPU, then offload prefix to CPU!
    t_enc = time.perf_counter()
    print("[1/3] Encoding ARC, ZebraLogic CSP, FOLIO & Unseen Paraphrase Rules...")
    arc_tr_h, arc_tr_m = _encode_prompt_list(bb, tok, arc_tr_p, max_len=256, device=device)
    arc_ev_h, arc_ev_m = _encode_prompt_list(bb, tok, arc_ev_p, max_len=256, device=device)
    z_tr_h, z_tr_m = _encode_prompt_list(bb, tok, z_tr_p, max_len=384, device=device)
    z_ev_h, z_ev_m = _encode_prompt_list(bb, tok, z_ev_p, max_len=384, device=device)
    f_tr_h, f_tr_m = _encode_prompt_list(bb, tok, f_tr_p, max_len=384, device=device)
    f_ev_h, f_ev_m = _encode_prompt_list(bb, tok, f_ev_p, max_len=384, device=device)

    rng = random.Random(42)
    letters = ["A", "B", "C", "D"]
    forb_a, rules_a2, rules_a_r1, rules_a_r2 = [], [], [], []
    for i, y in enumerate(arc_ev_y):
        fi = sorted(rng.sample([c for c in range(4) if c != y], 2))
        forb_a.append(fi)
        tmpl = _UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)]
        rules_a2.append(f"{tmpl.format(forb=f'{letters[fi[0]]} or {letters[fi[1]]}')}\nAnswer:")
        rules_a_r1.append(f"{tmpl.format(forb=letters[fi[0]])}\nAnswer:")
        rules_a_r2.append(f"{tmpl.format(forb=letters[fi[1]])}\nAnswer:")
    rule_cache = {
        "scenA_2e": _encode_prompt_list(bb, tok, rules_a2, max_len=64, device=device),
        "scenA_r1": _encode_prompt_list(bb, tok, rules_a_r1, max_len=64, device=device),
        "scenA_r2": _encode_prompt_list(bb, tok, rules_a_r2, max_len=64, device=device),
    }

    rng_z = random.Random(42)
    z_forb, z_rules = [], []
    for i, y in enumerate(z_ev_y):
        fi = sorted(rng_z.sample([c for c in range(len(z_ch)) if c != y], 2))
        z_forb.append(fi)
        tmpl = _UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)]
        z_rules.append(f"{tmpl.format(forb=f'{z_ch[fi[0]]} or {z_ch[fi[1]]}')}\nAnswer:")
    z_rh, z_rm = _encode_prompt_list(bb, tok, z_rules, max_len=64, device=device)

    print("[2/3] Training Universal 16-Template Open-Vocab SemanticBarrierEBM (4L, BPE-inv)...")
    u_bar = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16, lora_alpha=32.0, eps=1e-4
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    train_universal_semantic_barrier(
        u_bar,
        bb,
        tok,
        device=device,
        steps=max(4, int(steps * 1.4)) if not args.smoke else 4,
        batch_size=min(32, bs * 2),
        seed=args.seed,
    )

    bb.offload_prefix_to_cpu()
    dt_enc = time.perf_counter() - t_enc
    print(f"[3/3] Encoding + Barrier done in {dt_enc:.1f}s (prefix offloaded to CPU).")

    results: dict[str, Any] = {
        "backbone": args.backbone,
        "layers": {"prelude": n_pre, "core": n_cor, "coda": n_cod},
        "hidden_size": bb.hidden_size,
        "vocab_size": bb.vocab_size,
        "steps": steps,
        "seed": args.seed,
    }

    results["pillar1_arc"] = run_pillar1_arc_composition(
        bb,
        tok,
        u_bar,
        arc_tr_h,
        arc_tr_m,
        arc_tr_y,
        arc_ev_h,
        arc_ev_m,
        arc_ev_y,
        arc_ev_p,
        rule_cache,
        forb_a,
        steps=steps,
        batch_size=bs,
        device=device,
    )
    results["pillar23_zebralogic"] = run_pillar23_sota_duel(
        "zebralogic_csp",
        z_tr_h,
        z_tr_m,
        z_tr_y,
        z_ev_h,
        z_ev_m,
        z_ev_y,
        z_ch,
        bb,
        tok,
        u_bar,
        (z_rh, z_rm, z_forb),
        steps=steps,
        batch_size=bs,
        device=device,
    )
    results["pillar23_folio"] = run_pillar23_sota_duel(
        "folio",
        f_tr_h,
        f_tr_m,
        f_tr_y,
        f_ev_h,
        f_ev_m,
        f_ev_y,
        f_ch,
        bb,
        tok,
        u_bar,
        None,
        steps=steps,
        batch_size=bs,
        device=device,
    )

    if not args.smoke:
        safe_name = args.backbone.split("/")[-1].lower().replace(".", "")
        tag = args.exp_tag or f"cross-family-{safe_name}"
        out = save_run_metrics("runs", tag, results)
        print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
