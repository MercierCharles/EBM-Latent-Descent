"""Qwen3-1.7B Scale-Up SOTA Duel (with Direct-Readout RecLogic-EBM v2).

Evaluates all 6 SOTA methods (`Greedy`, `B0-LoRA`, `B1 Pause Tokens`, `B2 Looped Huginn`,
`Ours RecLogic-EBM v2 (direct readout + Equilibrium Energy Halting)`, `Ours L28-MM-EBM`)
on frozen `Qwen/Qwen3-1.7B` across 4 high-signal benchmarks (3 Pure Logic + 1 General):
  1. `folio`             — First-Order Logic (1,001 train / 203 val)
  2. `logical_deduction` — Multi-Constraint Ordering CSP (1,200 train / 300 val)
  3. `zebralogic_csp`    — Unseen Einstein CSP Grids (1,200 train / 500 unseen test)
  4. `boolq`             — Classic Reading Comprehension (2,000 train / 1,000 val)
"""

from __future__ import annotations

import argparse
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from audit_overfit_and_ood import _UNSEEN_PARAPHRASES, train_universal_semantic_barrier
from benchmark_classic_general import _load_boolq
from benchmark_energy_composition import _encode_prompt_list
from benchmark_l28_multimodal_composition import _compute_z0
from benchmark_semantic_ebm_composition import compose_semantic_ebm
from benchmark_sota_pure_logic import (
    _eval_metrics,
    _load_bigbench_task,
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
)
from latent_posttrain.methods.ebm_recurrent_logic import RecurrentLatentLogicEBM
from latent_posttrain.pipelines.flow_distill import pick_device


def run_duel_v2(
    task_id: str,
    tr_p: list[str],
    tr_y: list[int],
    ev_p: list[str],
    ev_y: list[int],
    choices: list[str],
    backbone: SplitBackbone,
    tokenizer: Any,
    u_bar: SemanticBarrierEBM,
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
    max_len: int = 384,
    run_csp_compose: bool = False,
) -> dict[str, Any]:
    print(f"\n================ 1.7B SOTA DUEL (v2): {task_id} ================")
    choice_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in choices]
    choice_t = torch.tensor(choice_ids, device=device)
    n_tr, n_ev = len(tr_y), len(ev_y)

    tr_h, tr_m = _encode_prompt_list(backbone, tokenizer, tr_p, max_len=max_len, device=device)
    ev_h, ev_m = _encode_prompt_list(backbone, tokenizer, ev_p, max_len=max_len, device=device)
    tr_h0, ev_h0 = tr_h[:, -1, :].clone(), ev_h[:, -1, :].clone()
    tr_z0 = _compute_z0(backbone, tr_h, tr_m, device)
    ev_z0 = _compute_z0(backbone, ev_h, ev_m, device)
    tr_tgt_id = torch.tensor([choice_ids[y] for y in tr_y], dtype=torch.long)
    tr_tgt_cls = torch.tensor(tr_y, dtype=torch.long)

    @torch.no_grad()
    def _batched_eval(
        fn: Any, hs: torch.Tensor, ms: torch.Tensor, ys: list[int]
    ) -> dict[str, float]:
        lgs = []
        for s in range(0, len(ys), 16):
            e = min(s + 16, len(ys))
            lgs.append(fn(hs[s:e].to(device), ms[s:e].to(device)).float()[:, choice_t].cpu())
        return _eval_metrics(torch.cat(lgs), ys)

    # 1. Greedy
    r_greedy = _batched_eval(
        lambda h, m: backbone.run_coda(h, attention_mask=m, last_token_only=True)[:, -1, :],
        ev_h, ev_m, ev_y,
    )

    # 2. B0 LoRA
    b0 = LoRACodaBaseline(backbone, rank=16, alpha=32.0).move_to_device(
        device, dtype=torch.bfloat16
    )
    _train_ce_single_step(
        b0, lambda h, m: b0.forward_logits(backbone, h, attention_mask=m),
        tr_h, tr_m, tr_tgt_id, steps=steps, batch_size=batch_size, lr=1.5e-4, device=device,
    )
    r_b0 = _batched_eval(
        lambda h, m: b0.forward_logits(backbone, h, attention_mask=m), ev_h, ev_m, ev_y
    )

    # 3. B1 Pause Tokens
    b1 = PauseTokenCoda(backbone, num_pause=6, rank=16, alpha=32.0).move_to_device(
        device, dtype=torch.bfloat16
    )
    b1.set_latent_scale(tr_h0)
    _train_ce_single_step(
        b1, lambda h, m: b1.forward_logits(backbone, h, attention_mask=m),
        tr_h, tr_m, tr_tgt_id, steps=steps, batch_size=batch_size, lr=1.5e-4, device=device,
    )
    r_b1 = _batched_eval(
        lambda h, m: b1.forward_logits(backbone, h, attention_mask=m), ev_h, ev_m, ev_y
    )

    # 4. B2 Looped (Huginn-style)
    b2 = LoopedTransformerCoda(
        backbone, num_layers=4, num_thoughts=6, rank=16, alpha=32.0
    ).move_to_device(device, dtype=torch.bfloat16)
    b2.set_latent_scale(tr_h0)
    b2_params = [p for p in b2.parameters() if p.requires_grad]
    b2_opt = torch.optim.AdamW(b2_params, lr=1.5e-4, weight_decay=0.01)
    b2_sched = torch.optim.lr_scheduler.CosineAnnealingLR(b2_opt, T_max=steps, eta_min=1e-5)
    b2.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        t_r = int(torch.randint(2, 5, (1,)).item())
        lg = b2.forward_logits_trajectory(
            backbone, tr_h[idx].to(device), steps=t_r, attention_mask=tr_m[idx].to(device)
        )[-1].float()
        loss = F.cross_entropy(lg, tr_tgt_id[idx].to(device))
        b2_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(b2_params, 1.0)
        b2_opt.step()
        b2_sched.step()
    b2.eval()
    r_b2_t4 = _batched_eval(
        lambda h, m: b2.forward_logits_trajectory(backbone, h, steps=4, attention_mask=m)[-1],
        ev_h, ev_m, ev_y,
    )
    r_b2_t6 = _batched_eval(
        lambda h, m: b2.forward_logits_trajectory(backbone, h, steps=6, attention_mask=m)[-1],
        ev_h, ev_m, ev_y,
    )

    # 5. Ours-1 v2: Direct-Readout RecurrentLatentLogicEBM + Equilibrium Energy Halting!
    rec = RecurrentLatentLogicEBM(
        backbone, num_layers=4, num_thoughts=6, use_lora=True, lora_rank=16, dropout=0.10
    ).move_to_device(device, rec_dtype=torch.bfloat16)
    rec.set_latent_scale(tr_h0)
    r_opt = torch.optim.AdamW(rec.parameter_groups(rec_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01))
    r_sched = torch.optim.lr_scheduler.CosineAnnealingLR(r_opt, T_max=steps, eta_min=1e-5)
    rec.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        cb, mb, h0b = tr_h[idx].to(device), tr_m[idx].to(device), tr_h0[idx].to(device)
        tid, tcl = tr_tgt_id[idx].to(device), tr_tgt_cls[idx].to(device)
        t_r = int(torch.randint(2, 5, (1,)).item())
        traj = rec.forward_trajectory(
            backbone, cb, h0b, steps=t_r, ctx_mask=mb, return_direct_logits=True
        )
        lg = traj["logits_final"].float()
        loss_ce = F.cross_entropy(lg, tid)
        loss_fp = 0.02 * traj["fp_energies"][:, -1].mean()
        with torch.no_grad():
            is_w = (lg[:, choice_t].argmax(-1) != tcl).float()
        loss_v = 0.10 * F.mse_loss(torch.tanh(traj["verify_energies"][:, -1]), is_w)
        loss = loss_ce + loss_fp + loss_v
        r_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rec.parameters(), 1.0)
        r_opt.step()
        r_sched.step()
    rec.eval()

    lg_t4, lg_t6, lg_halt, halt_ts = [], [], [], []
    with torch.no_grad():
        for s in range(0, n_ev, 16):
            e = min(s + 16, n_ev)
            cb, mb, h0b = ev_h[s:e].to(device), ev_m[s:e].to(device), ev_h0[s:e].to(device)
            traj = rec.forward_trajectory(
                backbone, cb, h0b, steps=6, ctx_mask=mb, return_direct_logits=True
            )
            dl = [x.float()[:, choice_t].cpu() for x in traj["direct_logits"]]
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

    # 6. Ours-2: L28 MultimodalPretrainedEBM + CSP Composition
    m_cfg = MethodConfig(
        name="ebm", steps=6, ebm_d_model=512, ebm_score_layers=2,
        ebm_dropout=0.1, ebm_step_size=0.35, ebm_epsilon=0.80,
    )
    mm = MultimodalPretrainedEBM(
        backbone, m_cfg, num_modes=min(6, max(4, len(choices))), valley_sep=12.0,
        num_ctx_layers=4, xattn_gamma=0.0, use_lora=True, lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    mm.set_latent_scale(tr_z0)
    mm_opt = torch.optim.AdamW(mm.parameter_groups(ctx_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01))
    mm_sched = torch.optim.lr_scheduler.CosineAnnealingLR(mm_opt, T_max=steps, eta_min=1e-5)
    scale = mm.h_rms_scale.to(device=device, dtype=torch.float32)
    mm.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        cb, mb, z0b = tr_h[idx].to(device), tr_m[idx].to(device), tr_z0[idx].to(device)
        tid = tr_tgt_id[idx].to(device)
        mem = mm.encode_context(backbone, cb, ctx_mask=mb, anchor_h=z0b)
        l_bel = F.cross_entropy(mem["belief_logits"], tid)
        lg_m = decode_coda_hidden_fp32(backbone, mem["mus"] * scale)
        l_val = F.cross_entropy(
            lg_m.reshape(batch_size * mm.num_modes, -1), mem["top_ids"].detach().reshape(-1)
        )
        loss = l_bel + 0.5 * l_val + 0.02 * mem["delta"].pow(2).mean()
        mm_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0)
        mm_opt.step()
        mm_sched.step()
    mm.eval()

    r_mm = _batched_eval(
        lambda h, m: mm.encode_context(backbone, h, ctx_mask=m)["belief_logits"], ev_h, ev_m, ev_y
    )

    csp_res: dict[str, Any] = {}
    if run_csp_compose and len(choices) >= 4:
        rng = random.Random(42)
        forb_lists, rule_ps = [], []
        for i, g in enumerate(ev_y):
            wrongs = [c for c in range(len(choices)) if c != g]
            fi = sorted(rng.sample(wrongs, 2))
            forb_lists.append(fi)
            fstr = f"{choices[fi[0]]} or {choices[fi[1]]}"
            tmpl = _UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)]
            rule_ps.append(f"{tmpl.format(forb=fstr)}\nAnswer:")
        ph, pm = _encode_prompt_list(backbone, tokenizer, rule_ps, max_len=64, device=device)
        t_c = time.perf_counter()
        preds_c = []
        with torch.no_grad():
            for s in range(0, n_ev, 16):
                e = min(s + 16, n_ev)
                mb = ev_m[s:e].to(device)
                mem_s = mm.encode_context(
                    backbone, ev_h[s:e].to(device), ctx_mask=mb, anchor_h=ev_z0[s:e].to(device)
                )
                me_p = u_bar.encode_context(
                    backbone, ph[s:e].to(device), ctx_mask=pm[s:e].to(device)
                )
                pm_d = {"p_forb": me_p["p_forb"].to(dtype=torch.bfloat16)}
                zk = compose_semantic_ebm(
                    backbone, mm, u_bar, mem_s, [pm_d], mb, ev_z0[s:e].to(device),
                    w_pol=8.0, steps=1, step_size=0.35, eps_rel=1.0, multi_chain=True,
                )
                lg_c = decode_coda_hidden_fp32(backbone, zk)[:, choice_t]
                preds_c.extend(lg_c.argmax(-1).cpu().tolist())
        dt_ms = round((time.perf_counter() - t_c) * 1000.0, 1)
        csp_res = {
            "unseen_paraphrase_compliance": round(
                sum(int(p not in forb_lists[i]) for i, p in enumerate(preds_c)) / n_ev, 4
            ),
            "csp_composed_acc": round(
                sum(int(p == ev_y[i]) for i, p in enumerate(preds_c)) / n_ev, 4
            ),
            "compose_ms": dt_ms,
        }

    print(f"  Base Greedy (K=0)         | val={r_greedy}")
    print(f"  B0 LoRA (T=1)             | val={r_b0}")
    print(f"  B1 Pause Tokens (M=6)     | val={r_b1}")
    print(f"  B2 Looped (Huginn T=4/6)  | T=4:{r_b2_t4} | T=6:{r_b2_t6}")
    print(f"  Ours RecLogic v2 (T=4/6)  | T=4:{r_rec_t4} | T=6:{r_rec_t6} | Halt:{r_rec_halt}")
    print(f"  Ours L28-MM-EBM (M=6)     | val={r_mm}")
    if csp_res:
        print(f"  Ours L28-MM-EBM + CSP     | {csp_res}")

    return {
        "n_train": n_tr,
        "n_eval": n_ev,
        "greedy": r_greedy,
        "b0_lora": r_b0,
        "b1_pause": r_b1,
        "b2_looped": {"T=4": r_b2_t4, "T=6": r_b2_t6},
        "ours_rec_ebm_v2": {"T=4": r_rec_t4, "T=6": r_rec_t6, "halt": r_rec_halt},
        "ours_l28_mm_ebm": {"val": r_mm, "csp_compose": csp_res},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-1.7B SOTA Pure-Logic & General Duel")
    parser.add_argument("--backbone", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="sota-duel-v2-qwen17b")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    bb = SplitBackbone.from_config(
        BackboneConfig(name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True),
        device=device,
    )
    tok = AutoTokenizer.from_pretrained(args.backbone)

    u_bar = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    train_universal_semantic_barrier(u_bar, bb, tok, device=device, steps=300, seed=args.seed)
    u_bar.eval()

    results: dict[str, Any] = {"backbone": args.backbone, "steps": args.steps}

    tr_p, tr_y, va_p, va_y, ch = _load_folio()
    results["folio"] = run_duel_v2(
        "folio", tr_p, tr_y, va_p, va_y, ch, bb, tok, u_bar,
        steps=args.steps, batch_size=args.batch_size, device=device, max_len=360,
    )

    tr_p, tr_y, va_p, va_y, ch = _load_bigbench_task("logical_deduction", 1200, 300, args.seed)
    results["logical_deduction"] = run_duel_v2(
        "logical_deduction", tr_p, tr_y, va_p, va_y, ch, bb, tok, u_bar,
        steps=args.steps, batch_size=args.batch_size, device=device, max_len=320,
        run_csp_compose=True,
    )

    tr_p, tr_y, te_p, te_y, ch = _load_zebralogic_csp(1200, 500, args.seed)
    results["zebralogic_csp"] = run_duel_v2(
        "zebralogic_csp", tr_p, tr_y, te_p, te_y, ch, bb, tok, u_bar,
        steps=args.steps, batch_size=args.batch_size, device=device, max_len=420,
        run_csp_compose=True,
    )

    tr_p, tr_y, va_p, va_y, ch = _load_boolq(2000, 1000, args.seed)
    results["boolq"] = run_duel_v2(
        "boolq", tr_p, tr_y, va_p, va_y, ch, bb, tok, u_bar,
        steps=args.steps, batch_size=args.batch_size, device=device, max_len=320,
    )

    out = save_run_metrics("runs", args.exp_tag, results)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
