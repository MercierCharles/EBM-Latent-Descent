"""SOTA 2025-2026 Pure-Logic Duel: Base vs B0-LoRA vs Pause vs Looped vs Our EBMs.

Compares 6 methods head-to-head on the EXACT SAME frozen LLM (Qwen3-0.6B / Qwen3-1.7B,
ZERO CoT, matched LoRA rank=16) across FIVE iconic pure-logic benchmarks where long-context
retrieval helps 0%:
  1. `folio`         — First-Order Logic Inference (True / False / Uncertain, 1001 tr / 203 val)
  2. `fallacies`     — Formal Fallacies & Syllogisms (Valid / Invalid, 2000 tr / 1000 val)
  3. `shuffled`      — Tracking Shuffled Objects (multi-step state tracking, 2000 tr / 750 val)
  4. `deduction`     — Logical Deduction (ordering CSP, 1200 tr / 300 val)
  5. `zebralogic`    — ZebraLogic CSP grids (disjoint puzzles: 650 train / 350 unseen test!)

Methods compared:
  - Base:   Greedy (K=0)
  - B0:     LoRA Coda (T=1, static single-pass adapter)
  - B1:     Pause Tokens (M=6, T=1, Goyal et al. / SPOT)
  - B2:     Looped Transformer (Huginn-style, Geiping et al. 2025, blind T=4 & T=6 looping)
  - Ours-1: RecurrentLatentLogicEBM (M=6 bidirectional thoughts + Equilibrium Energy Halting)
  - Ours-2: L28 MultimodalPretrainedEBM (M=6 nat-calibrated valleys + zero-shot CSP constraint
            composition with Universal Open-Vocab Barrier on UNSEEN paraphrases!)

Reports train & held-out eval accuracy, CE, ECE, AUROC, and overthinking stability (T=4 vs T=6).
"""

from __future__ import annotations

import argparse
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from audit_overfit_and_ood import _UNSEEN_PARAPHRASES, train_universal_semantic_barrier
from benchmark_energy_composition import _encode_prompt_list
from benchmark_l28_multimodal_composition import _compute_z0
from benchmark_semantic_ebm_composition import compose_semantic_ebm
from datasets import load_dataset
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import compute_calibration_suite, save_run_metrics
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
from latent_posttrain.pipelines.common import decode_from_core_seq
from latent_posttrain.pipelines.flow_distill import pick_device

_LETTERS = ["A", "B", "C", "D", "E", "F", "G"]


def _load_folio() -> tuple[list[str], list[int], list[str], list[int], list[str]]:
    choices = ["True", "False", "Uncertain"]
    lbl_map = {"true": 0, "false": 1, "uncertain": 2}

    def _fmt(split: str) -> tuple[list[str], list[int]]:
        ds = load_dataset("tasksource/folio", split=split)
        ps, ys = [], []
        for r in ds:
            lb = str(r["label"]).strip().lower()
            if lb not in lbl_map:
                continue
            ps.append(
                f"Premises:\n{str(r['premises']).strip()}\n\n"
                f"Conclusion: {str(r['conclusion']).strip()}\n"
                "Based strictly on the premises, is the conclusion True, False, or Uncertain? "
                "Respond with only True, False, or Uncertain.\nAnswer:"
            )
            ys.append(lbl_map[lb])
        return ps, ys

    tr_p, tr_y = _fmt("train")
    va_p, va_y = _fmt("validation")
    return tr_p, tr_y, va_p, va_y, choices


def _load_bigbench_task(
    cfg: str, max_tr: int, max_va: int, seed: int
) -> tuple[list[str], list[int], list[str], list[int], list[str]]:
    rng = random.Random(seed)

    def _fmt(split: str, lim: int) -> tuple[list[str], list[int], list[str]]:
        ds = load_dataset("tasksource/bigbench", cfg, split=split)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        if cfg == "formal_fallacies_syllogisms_negation":
            ps, ys = [], []
            for idx in idxs[:lim]:
                r = ds[idx]
                lbl = 0 if str(r["targets"][0]).strip().lower() == "valid" else 1
                ps.append(
                    f"{str(r['inputs']).strip()}\n"
                    "Is the argument deductively valid or invalid? "
                    "Respond with only Valid or Invalid.\nAnswer:"
                )
                ys.append(lbl)
            return ps, ys, ["Valid", "Invalid"]

        ps, ys, max_k = [], [], 0
        for idx in idxs[:lim]:
            r = ds[idx]
            mct = list(r["multiple_choice_targets"])
            mcs = list(r["multiple_choice_scores"])
            if not mct or len(mct) > len(_LETTERS) or 1 not in mcs:
                continue
            g = mcs.index(1)
            max_k = max(max_k, len(mct))
            inp = str(r["inputs"]).strip()
            if inp.endswith("Answer:"):
                inp = inp[: -len("Answer:")].strip()
            opts = "\n".join(f"{_LETTERS[i]}. {t}" for i, t in enumerate(mct))
            vstr = ", ".join(_LETTERS[: len(mct)])
            ps.append(
                f"{inp}\nOptions:\n{opts}\n"
                f"Respond with only the letter of the correct option ({vstr}).\nAnswer:"
            )
            ys.append(g)
        return ps, ys, _LETTERS[:max_k]

    tr_p, tr_y, c1 = _fmt("train", max_tr)
    va_p, va_y, c2 = _fmt("validation", max_va)
    return tr_p, tr_y, va_p, va_y, (c2 if len(c2) > len(c1) else c1)


def _load_zebralogic_csp(
    max_tr: int = 1200, max_te: int = 500, seed: int = 42
) -> tuple[list[str], list[int], list[str], list[int], list[str]]:
    """Build strictly puzzle-disjoint ZebraLogic CSP benchmark (2..5 house grids -> A..E)."""
    rng = random.Random(seed)
    ds = load_dataset("WildEval/ZebraLogic", "grid_mode", split="test")
    puzzles = [dict(r) for r in ds if len(r["solution"]["rows"]) <= 5]
    rng.shuffle(puzzles)
    cut = int(len(puzzles) * 0.65)
    tr_puz, te_puz = puzzles[:cut], puzzles[cut:]

    def _expand(p_list: list[dict[str, Any]], lim: int) -> tuple[list[str], list[int]]:
        ps, ys = [], []
        for pz in p_list:
            header = pz["solution"]["header"]
            rows = pz["solution"]["rows"]
            n_h = len(rows)
            # Sample up to 2 attribute queries per puzzle
            cols = list(range(1, len(header)))
            rng.shuffle(cols)
            for col in cols[:2]:
                r_idx = rng.randrange(n_h)
                val = rows[r_idx][col]
                attr = header[col]
                opts = "\n".join(f"{_LETTERS[i]}. House {rows[i][0]}" for i in range(n_h))
                vstr = ", ".join(_LETTERS[:n_h])
                p_txt = str(pz["puzzle"]).strip()
                ps.append(
                    f"{p_txt}\n\nQuestion: Which house has {attr} = {val}?\n"
                    f"Options:\n{opts}\n"
                    f"Respond with only the letter ({vstr}).\nAnswer:"
                )
                ys.append(r_idx)
                if len(ps) >= lim:
                    return ps, ys
        return ps, ys

    tr_p, tr_y = _expand(tr_puz, max_tr)
    te_p, te_y = _expand(te_puz, max_te)
    return tr_p, tr_y, te_p, te_y, _LETTERS[:5]


def _load_zebralogic_csp_masked(
    max_tr: int = 1200,
    max_te: int = 350,
    seed: int = 42,
    queries_per_test_puzzle: int = 1,
) -> tuple[list[str], list[int], list[int], list[str], list[int], list[int], list[str]]:
    """Puzzle-disjoint ZebraLogic CSP with exact per-puzzle option counts `n_opts`!

    Fixes the 3-house softmax deflation bug by returning exact `n_opts` per sample so
    evaluation masks out impossible letters (`>= n_opts`) before softmax/ECE/Brier/AUROC,
    and defaults to 1 query per test puzzle so all test samples are strictly independent.
    """
    rng = random.Random(seed)
    ds = load_dataset("WildEval/ZebraLogic", "grid_mode", split="test")
    puzzles = [dict(r) for r in ds if len(r["solution"]["rows"]) <= 5]
    rng.shuffle(puzzles)
    cut = int(len(puzzles) * 0.65)
    tr_puz, te_puz = puzzles[:cut], puzzles[cut:]

    def _expand(
        p_list: list[dict[str, Any]], lim: int, q_per_pz: int
    ) -> tuple[list[str], list[int], list[int]]:
        ps, ys, ns = [], [], []
        for pz in p_list:
            header = pz["solution"]["header"]
            rows = pz["solution"]["rows"]
            n_h = len(rows)
            cols = list(range(1, len(header)))
            rng.shuffle(cols)
            for col in cols[:q_per_pz]:
                r_idx = rng.randrange(n_h)
                val = rows[r_idx][col]
                attr = header[col]
                opts = "\n".join(f"{_LETTERS[i]}. House {rows[i][0]}" for i in range(n_h))
                vstr = ", ".join(_LETTERS[:n_h])
                p_txt = str(pz["puzzle"]).strip()
                ps.append(
                    f"{p_txt}\n\nQuestion: Which house has {attr} = {val}?\n"
                    f"Options:\n{opts}\n"
                    f"Respond with only the letter ({vstr}).\nAnswer:"
                )
                ys.append(r_idx)
                ns.append(n_h)
                if len(ps) >= lim:
                    return ps, ys, ns
        return ps, ys, ns

    tr_p, tr_y, tr_n = _expand(tr_puz, max_tr, 2)
    te_p, te_y, te_n = _expand(te_puz, max_te, queries_per_test_puzzle)
    return tr_p, tr_y, tr_n, te_p, te_y, te_n, _LETTERS[:5]


def _eval_metrics(
    logits_k: torch.Tensor, labels: list[int], valid_counts: list[int] | None = None
) -> dict[str, float]:
    lg = logits_k.detach().float().clone()
    if valid_counts is not None:
        for i, n_v in enumerate(valid_counts):
            if n_v < lg.shape[-1]:
                lg[i, n_v:] = -1e9
    return compute_calibration_suite(lg, labels, num_bins=15)


def _train_ce_single_step(
    model: torch.nn.Module,
    fwd_fn: Any,
    tr_h: torch.Tensor,
    tr_m: torch.Tensor,
    tr_tgt_id: torch.Tensor,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    device: torch.device,
) -> None:
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    n_tr = int(tr_h.shape[0])
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        lg = fwd_fn(tr_h[idx].to(device), tr_m[idx].to(device)).float()
        loss = F.cross_entropy(lg, tr_tgt_id[idx].to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
    model.eval()


def run_duel(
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
    print(f"\n================ SOTA PURE-LOGIC DUEL: {task_id} ================")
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
        for s in range(0, len(ys), 32):
            e = min(s + 32, len(ys))
            lgs.append(fn(hs[s:e].to(device), ms[s:e].to(device)).float()[:, choice_t].cpu())
        return _eval_metrics(torch.cat(lgs), ys)

    # 1. Base: Greedy (K=0)
    r_greedy = _batched_eval(
        lambda h, m: backbone.run_coda(h, attention_mask=m, last_token_only=True)[:, -1, :],
        ev_h, ev_m, ev_y,
    )

    # 2. B0: LoRA Coda (T=1)
    b0 = LoRACodaBaseline(backbone, rank=16, alpha=32.0).move_to_device(
        device, dtype=torch.bfloat16
    )
    _train_ce_single_step(
        b0, lambda h, m: b0.forward_logits(backbone, h, attention_mask=m),
        tr_h, tr_m, tr_tgt_id, steps=steps, batch_size=batch_size, lr=2e-4, device=device,
    )
    r_b0_va = _batched_eval(
        lambda h, m: b0.forward_logits(backbone, h, attention_mask=m), ev_h, ev_m, ev_y
    )
    r_b0_tr = _batched_eval(
        lambda h, m: b0.forward_logits(backbone, h, attention_mask=m),
        tr_h[: min(n_tr, 400)], tr_m[: min(n_tr, 400)], tr_y[: min(n_tr, 400)],
    )

    # 3. B1: Pause Tokens (M=6, T=1)
    b1 = PauseTokenCoda(backbone, num_pause=6, rank=16, alpha=32.0).move_to_device(
        device, dtype=torch.bfloat16
    )
    b1.set_latent_scale(tr_h0)
    _train_ce_single_step(
        b1, lambda h, m: b1.forward_logits(backbone, h, attention_mask=m),
        tr_h, tr_m, tr_tgt_id, steps=steps, batch_size=batch_size, lr=2e-4, device=device,
    )
    r_b1_va = _batched_eval(
        lambda h, m: b1.forward_logits(backbone, h, attention_mask=m), ev_h, ev_m, ev_y
    )
    r_b1_tr = _batched_eval(
        lambda h, m: b1.forward_logits(backbone, h, attention_mask=m),
        tr_h[: min(n_tr, 400)], tr_m[: min(n_tr, 400)], tr_y[: min(n_tr, 400)],
    )

    # 4. B2: Looped Transformer (Huginn-style, blind T=2..4 train -> T=4 & T=6 eval, NO energy!)
    b2 = LoopedTransformerCoda(
        backbone, num_layers=4, num_thoughts=6, rank=16, alpha=32.0
    ).move_to_device(device, dtype=torch.bfloat16)
    b2.set_latent_scale(tr_h0)
    b2_params = [p for p in b2.parameters() if p.requires_grad]
    b2_opt = torch.optim.AdamW(b2_params, lr=2e-4, weight_decay=0.01)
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

    # 5. Ours-1: RecurrentLatentLogicEBM (same 4 LoRA layers + Equilibrium Energy Halting!)
    rec = RecurrentLatentLogicEBM(
        backbone, num_layers=4, num_thoughts=6, use_lora=True, lora_rank=16, dropout=0.10
    ).move_to_device(device, rec_dtype=torch.bfloat16)
    rec.set_latent_scale(tr_h0)
    r_opt = torch.optim.AdamW(rec.parameter_groups(rec_lr=2e-4, head_lr=4e-4, weight_decay=0.01))
    r_sched = torch.optim.lr_scheduler.CosineAnnealingLR(r_opt, T_max=steps, eta_min=1e-5)
    rec.train()
    for _ in range(steps):
        idx = torch.randint(0, n_tr, (batch_size,))
        cb, mb, h0b = tr_h[idx].to(device), tr_m[idx].to(device), tr_h0[idx].to(device)
        tid, tcl = tr_tgt_id[idx].to(device), tr_tgt_cls[idx].to(device)
        t_r = int(torch.randint(2, 5, (1,)).item())
        traj = rec.forward_trajectory(backbone, cb, h0b, steps=t_r, ctx_mask=mb)
        lg = decode_from_core_seq(backbone, cb, traj["h_final"], attention_mask=mb).float()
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

    lg_rec_t4, lg_rec_t6, lg_rec_halt, halt_ts = [], [], [], []
    with torch.no_grad():
        for s in range(0, n_ev, 32):
            e = min(s + 32, n_ev)
            cb, mb, h0b = ev_h[s:e].to(device), ev_m[s:e].to(device), ev_h0[s:e].to(device)
            traj = rec.forward_trajectory(backbone, cb, h0b, steps=6, ctx_mask=mb)
            lg_rec_t4.append(
                decode_from_core_seq(backbone, cb, traj["h_steps"][3], attention_mask=mb)
                .float()[:, choice_t].cpu()
            )
            lg_rec_t6.append(
                decode_from_core_seq(backbone, cb, traj["h_steps"][5], attention_mask=mb)
                .float()[:, choice_t].cpu()
            )
            bt = traj["total_energies"].argmin(dim=-1)
            hh = torch.stack([traj["h_steps"][int(bt[bi])][bi] for bi in range(e - s)], dim=0)
            lg_rec_halt.append(
                decode_from_core_seq(backbone, cb, hh, attention_mask=mb)
                .float()[:, choice_t].cpu()
            )
            halt_ts.extend((bt + 1).cpu().tolist())
    r_rec_t4 = _eval_metrics(torch.cat(lg_rec_t4), ev_y)
    r_rec_t6 = _eval_metrics(torch.cat(lg_rec_t6), ev_y)
    r_rec_halt = {
        **_eval_metrics(torch.cat(lg_rec_halt), ev_y),
        "avg_T": round(sum(halt_ts) / n_ev, 2),
    }

    # 6. Ours-2: L28 MultimodalPretrainedEBM (M=6, valley_sep=12)
    m_cfg = MethodConfig(
        name="ebm", steps=6, ebm_d_model=512, ebm_score_layers=2,
        ebm_dropout=0.1, ebm_step_size=0.35, ebm_epsilon=0.80,
    )
    mm = MultimodalPretrainedEBM(
        backbone, m_cfg, num_modes=min(6, max(4, len(choices))), valley_sep=12.0,
        num_ctx_layers=4, xattn_gamma=0.0, use_lora=True, lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    mm.set_latent_scale(tr_z0)
    mm_opt = torch.optim.AdamW(mm.parameter_groups(ctx_lr=2e-4, head_lr=5e-4, weight_decay=0.01))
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

    r_mm_va = _batched_eval(
        lambda h, m: mm.encode_context(backbone, h, ctx_mask=m)["belief_logits"], ev_h, ev_m, ev_y
    )
    r_mm_tr = _batched_eval(
        lambda h, m: mm.encode_context(backbone, h, ctx_mask=m)["belief_logits"],
        tr_h[: min(n_tr, 400)], tr_m[: min(n_tr, 400)], tr_y[: min(n_tr, 400)],
    )

    # Optional CSP compositional constraint elimination test (on UNSEEN paraphrases!)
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
            for s in range(0, n_ev, 32):
                e = min(s + 32, n_ev)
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
        comp = sum(int(p not in forb_lists[i]) for i, p in enumerate(preds_c)) / n_ev
        acc = sum(int(p == ev_y[i]) for i, p in enumerate(preds_c)) / n_ev
        csp_res = {
            "unseen_paraphrase_compliance": round(comp, 4),
            "csp_composed_acc": round(acc, 4),
            "compose_ms": dt_ms,
        }

    print(f"  Base Greedy (K=0)        | val={r_greedy}")
    print(f"  B0 LoRA (T=1)            | tr={r_b0_tr['acc']:.3f} val={r_b0_va}")
    print(f"  B1 Pause Tokens (M=6)    | tr={r_b1_tr['acc']:.3f} val={r_b1_va}")
    print(f"  B2 Looped (Huginn T=4/6) | T=4:{r_b2_t4} | T=6:{r_b2_t6}")
    print(f"  Ours RecLogic-EBM (T=4/6)| T=4:{r_rec_t4} | T=6:{r_rec_t6} | Halt:{r_rec_halt}")
    print(f"  Ours L28-MM-EBM (M=6)    | tr={r_mm_tr['acc']:.3f} val={r_mm_va}")
    if csp_res:
        print(f"  Ours L28-MM-EBM + CSP    | {csp_res}")

    return {
        "n_train": n_tr,
        "n_eval": n_ev,
        "num_choices": len(choices),
        "greedy": r_greedy,
        "b0_lora": {"train_acc": r_b0_tr["acc"], "val": r_b0_va},
        "b1_pause": {"train_acc": r_b1_tr["acc"], "val": r_b1_va},
        "b2_looped": {"T=4": r_b2_t4, "T=6": r_b2_t6},
        "ours_rec_ebm": {"T=4": r_rec_t4, "T=6": r_rec_t6, "halt": r_rec_halt},
        "ours_l28_mm_ebm": {"train_acc": r_mm_tr["acc"], "val": r_mm_va, "csp_compose": csp_res},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="SOTA 2025-2026 Pure-Logic 6-Method Duel")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="sota-pure-logic-duel-qwen06b")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    bb = SplitBackbone.from_config(
        BackboneConfig(name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True),
        device=device,
    )
    tok = AutoTokenizer.from_pretrained(args.backbone)

    print(f"\n=== Training Universal Open-Vocab Barrier ({args.backbone}, 0 logic data) ===")
    u_bar = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    train_universal_semantic_barrier(u_bar, bb, tok, device=device, steps=350, seed=args.seed)
    u_bar.eval()

    results: dict[str, Any] = {"backbone": args.backbone, "steps": args.steps}

    # 1. FOLIO (First-Order Logic)
    tr_p, tr_y, va_p, va_y, ch = _load_folio()
    results["folio"] = run_duel(
        "folio", tr_p, tr_y, va_p, va_y, ch, bb, tok, u_bar,
        steps=args.steps, batch_size=args.batch_size, device=device, max_len=384,
    )

    # 2. Formal Fallacies & Syllogisms
    tr_p, tr_y, va_p, va_y, ch = _load_bigbench_task(
        "formal_fallacies_syllogisms_negation", 2000, 1000, args.seed
    )
    results["formal_fallacies"] = run_duel(
        "formal_fallacies", tr_p, tr_y, va_p, va_y, ch, bb, tok, u_bar,
        steps=args.steps, batch_size=args.batch_size, device=device, max_len=320,
    )

    # 3. Tracking Shuffled Objects (multi-step state tracking)
    tr_p, tr_y, va_p, va_y, ch = _load_bigbench_task(
        "tracking_shuffled_objects", 2000, 750, args.seed
    )
    results["tracking_shuffled_objects"] = run_duel(
        "tracking_shuffled_objects", tr_p, tr_y, va_p, va_y, ch, bb, tok, u_bar,
        steps=args.steps, batch_size=args.batch_size, device=device, max_len=320,
        run_csp_compose=True,
    )

    # 4. Logical Deduction (multi-constraint ordering CSP)
    tr_p, tr_y, va_p, va_y, ch = _load_bigbench_task(
        "logical_deduction", 1200, 300, args.seed
    )
    results["logical_deduction"] = run_duel(
        "logical_deduction", tr_p, tr_y, va_p, va_y, ch, bb, tok, u_bar,
        steps=args.steps, batch_size=args.batch_size, device=device, max_len=320,
        run_csp_compose=True,
    )

    # 5. ZebraLogic CSP (disjoint Einstein puzzles!)
    tr_p, tr_y, te_p, te_y, ch = _load_zebralogic_csp(1200, 500, args.seed)
    results["zebralogic_csp"] = run_duel(
        "zebralogic_csp", tr_p, tr_y, te_p, te_y, ch, bb, tok, u_bar,
        steps=args.steps, batch_size=args.batch_size, device=device, max_len=448,
        run_csp_compose=True,
    )

    out = save_run_metrics("runs", args.exp_tag, results)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
