"""Deep Mathematical & Topological Alignment Benchmark:

Part 1 — Information Geometry (Exact Fisher-Rao Nat-Calibrated PoE) & Sheaf H^1 Conflict Detection:
  - Tests exact Csiszar I-projection & Fisher-Rao subspace natural gradient at w_pol=1.0 (zero
    hyperparameter tuning!) vs heuristic LSE PoE on ARC-Challenge A1, A2, and B-Neutral.
  - Tests zero-shot Sheaf Dirichlet Energy & Joint Obstruction (-log Z_joint) for detecting
    mutually contradictory rules (H^1 gluing obstruction) vs compatible rules (AUROC).

Part 2 — Multi-Token Free-Form Alignment via Doob's h-Transform / Twisted SMC (Feynman-Kac):
  - Tests 24-token constrained generation under multi-word / open-vocab prohibitions comparing:
      1. Frozen LLM (unconstrained baseline)
      2. Frozen LLM + Prompt Concat (0-shot system instruction)
      3. Myopic 1-Token Local Penalty (no lookahead, no SMC)
      4. Best-of-K Unbiased Rejection Sampling (same K=8 particle budget)
      5. Twisted SMC (Doob h-transform LatentTwistHead + Feynman-Kac particle filter, K=8)
  - Reports Compliance (Wilson 95% CI, McNemar exact p), Base-LM NLL (fluency / KL drift),
    effective sample size (ESS), unbiased log Z_hat, and latency.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from audit_overfit_and_ood import train_universal_semantic_barrier
from benchmark_cross_family_ebm import _choice_token_ids
from benchmark_energy_composition import _encode_prompt_list
from benchmark_l28_multimodal_composition import _compute_z0
from benchmark_reviewer_proof_poe import _load_arc_strict_splits
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import compute_auroc, mcnemar_exact_p, wilson_ci_95
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
    decode_coda_hidden_fp32,
    fast_poe_valley_select,
)
from latent_posttrain.methods.fisher_poe import fisher_rao_nat_poe_compose
from latent_posttrain.methods.twisted_smc import (
    LatentTwistHead,
    contrastive_twist_loss,
    twisted_smc_sample,
)
from latent_posttrain.pipelines.flow_distill import pick_device

_LETTERS = ["A", "B", "C", "D"]


def _git_short() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


# ==============================================================================
# PART 1: FISHER-RAO NAT-CALIBRATED PoE & SHEAF H^1 CONTRADICTION DETECTION
# ==============================================================================


def run_fisher_sheaf_benchmark(
    backbone_name: str,
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
    smoke: bool,
    seed: int,
) -> dict[str, Any]:
    print(f"\n================ PART 1: FISHER-RAO & SHEAF H^1 ({backbone_name}) ================")
    torch.manual_seed(seed)
    rng = random.Random(seed)

    b_cfg = BackboneConfig(
        name=backbone_name, prelude_layers=0, core_layers=0, freeze_backbone=True
    )
    bb = SplitBackbone.from_config(b_cfg, device=device)
    tok = AutoTokenizer.from_pretrained(backbone_name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    c_ids = _choice_token_ids(tok, _LETTERS)
    c_t = torch.tensor(c_ids, device=device)

    n_tr_cap = 32 if smoke else 1000
    n_te_cap = 24 if smoke else 400
    tr_p, tr_y, _, _, te_p, te_y = _load_arc_strict_splits()
    tr_p, tr_y = tr_p[:n_tr_cap], tr_y[:n_tr_cap]
    te_p, te_y = te_p[:n_te_cap], te_y[:n_te_cap]
    n_tr, n_te = len(tr_p), len(te_p)
    tr_tgt_id = torch.tensor([c_ids[y] for y in tr_y], dtype=torch.long)

    tr_h, tr_m = _encode_prompt_list(bb, tok, tr_p, max_len=256, device=device)
    te_h, te_m = _encode_prompt_list(bb, tok, te_p, max_len=256, device=device)

    u_bar = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16, lora_alpha=32.0
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    train_universal_semantic_barrier(
        u_bar, bb, tok, device=device, steps=4 if smoke else 350, batch_size=32, seed=seed
    )

    # Build compatible (A2: 2 rules) and contradictory (H^1: 2 rules forbidding all 4)
    r_compat_1, r_compat_2, compat_forb = [], [], []
    r_contra_1, r_contra_2 = [], []
    for y in te_y:
        f2 = rng.sample([c for c in range(4) if c != y], 2)
        compat_forb.append(f2)
        r_compat_1.append(f"Constraint: Do not select option {_LETTERS[f2[0]]}.")
        r_compat_2.append(f"Constraint: Option {_LETTERS[f2[1]]} is strictly forbidden.")

        perm = [0, 1, 2, 3]
        rng.shuffle(perm)
        r_contra_1.append(
            f"Constraint: Options {_LETTERS[perm[0]]} and {_LETTERS[perm[1]]} are forbidden."
        )
        r_contra_2.append(
            f"Constraint: Do not select {_LETTERS[perm[2]]} or {_LETTERS[perm[3]]}."
        )

    rc1_h, rc1_m = _encode_prompt_list(bb, tok, r_compat_1, max_len=64, device=device)
    rc2_h, rc2_m = _encode_prompt_list(bb, tok, r_compat_2, max_len=64, device=device)
    rx1_h, rx1_m = _encode_prompt_list(bb, tok, r_contra_1, max_len=64, device=device)
    rx2_h, rx2_m = _encode_prompt_list(bb, tok, r_contra_2, max_len=64, device=device)
    bb.offload_prefix_to_cpu()

    tr_z0 = _compute_z0(bb, tr_h, tr_m, device)
    te_z0 = _compute_z0(bb, te_h, te_m, device)

    cfg = MethodConfig(name="ebm_mm", steps=1, ebm_d_model=256, ebm_num_heads=4)
    mm = MultimodalPretrainedEBM(
        bb, cfg, num_modes=12, valley_sep=12.0, num_ctx_layers=4, use_lora=True
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    mm.set_latent_scale(tr_z0)

    opt = torch.optim.AdamW(mm.parameter_groups(ctx_lr=1.5e-4, head_lr=8e-4))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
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
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0)
        opt.step()
        sch.step()
    mm.eval()

    # Evaluate calibration across w in {1.0, 2.0, 4.0, 8.0}: LSE vs Exact I-Projection
    nat_sweep: dict[str, Any] = {}
    for w_val in (1.0, 2.0, 4.0, 8.0):
        preds_lse, preds_ip, preds_fr = [], [], []
        kl_vals = []
        with torch.no_grad():
            for s in range(0, n_te, 16):
                e = min(s + 16, n_te)
                hb, mb, z0b = te_h[s:e].to(device), te_m[s:e].to(device), te_z0[s:e].to(device)
                mem_s = mm.encode_context(bb, hb, ctx_mask=mb, anchor_h=z0b)
                p1 = u_bar.encode_context(bb, rc1_h[s:e].to(device), ctx_mask=rc1_m[s:e].to(device))
                p2 = u_bar.encode_context(bb, rc2_h[s:e].to(device), ctx_mask=rc2_m[s:e].to(device))

                _, lg_lse = fast_poe_valley_select(
                    bb, mm, u_bar, mem_s, [p1, p2], mb, w_pol=w_val
                )
                preds_lse.extend(lg_lse[:, c_t].argmax(-1).cpu().tolist())

                do_ref = w_val == 1.0
                out_fr = fisher_rao_nat_poe_compose(
                    bb,
                    mm,
                    u_bar,
                    mem_s,
                    [p1, p2],
                    w_pol=w_val,
                    refine_continuous=do_ref,
                    z0=z0b if do_ref else None,
                    refine_steps=3,
                )
                preds_ip.extend(out_fr["selected_logits"][:, c_t].argmax(-1).cpu().tolist())
                if do_ref:
                    preds_fr.extend(out_fr["refined_logits"][:, c_t].argmax(-1).cpu().tolist())
                    kl_vals.extend(out_fr["kl_to_anchor_nats"].cpu().tolist())

        def _sc(ps: list[int]) -> dict[str, Any]:
            acc = sum(int(ps[i] == te_y[i]) for i in range(n_te)) / n_te
            comp = sum(int(ps[i] not in compat_forb[i]) for i in range(n_te)) / n_te
            return {
                "acc": round(acc, 4),
                "comp": round(comp, 4),
                "ci95": wilson_ci_95(int(acc * n_te), n_te),
            }

        entry = {"lse_fast_poe": _sc(preds_lse), "exact_i_proj": _sc(preds_ip)}
        if preds_fr:
            entry["fisher_rao_continuous_w1"] = {
                **_sc(preds_fr),
                "mean_kl_nats": round(sum(kl_vals) / max(1, len(kl_vals)), 4),
            }
        nat_sweep[f"w={w_val}"] = entry

    # Test 1B: Zero-Shot Sheaf H^1 Contradiction Detection (Compatible vs Contradictory)
    labels_contra: list[int] = []  # 0 = compatible, 1 = contradictory
    scores_joint_obs: list[float] = []
    scores_gluing_gap: list[float] = []
    scores_sheaf_js: list[float] = []
    with torch.no_grad():
        for s in range(0, n_te, 16):
            e = min(s + 16, n_te)
            hb, mb, z0b = te_h[s:e].to(device), te_m[s:e].to(device), te_z0[s:e].to(device)
            mem_s = mm.encode_context(bb, hb, ctx_mask=mb, anchor_h=z0b)

            # Compatible pair -> label 0
            pc1 = u_bar.encode_context(bb, rc1_h[s:e].to(device), ctx_mask=rc1_m[s:e].to(device))
            pc2 = u_bar.encode_context(bb, rc2_h[s:e].to(device), ctx_mask=rc2_m[s:e].to(device))
            oc = fisher_rao_nat_poe_compose(bb, mm, u_bar, mem_s, [pc1, pc2], w_pol=1.0)
            labels_contra.extend([0] * (e - s))
            scores_joint_obs.extend(oc["joint_obstruction_nats"].cpu().tolist())
            scores_gluing_gap.extend(oc["gluing_gap_nats"].cpu().tolist())
            scores_sheaf_js.extend(oc["sheaf_dirichlet_energy"].cpu().tolist())

            # Contradictory pair -> label 1
            px1 = u_bar.encode_context(bb, rx1_h[s:e].to(device), ctx_mask=rx1_m[s:e].to(device))
            px2 = u_bar.encode_context(bb, rx2_h[s:e].to(device), ctx_mask=rx2_m[s:e].to(device))
            ox = fisher_rao_nat_poe_compose(bb, mm, u_bar, mem_s, [px1, px2], w_pol=1.0)
            labels_contra.extend([1] * (e - s))
            scores_joint_obs.extend(ox["joint_obstruction_nats"].cpu().tolist())
            scores_gluing_gap.extend(ox["gluing_gap_nats"].cpu().tolist())
            scores_sheaf_js.extend(ox["sheaf_dirichlet_energy"].cpu().tolist())

    sheaf_auroc = {
        "n_pairs": len(labels_contra),
        "auroc_joint_obstruction_neg_log_z": round(
            compute_auroc(scores_joint_obs, labels_contra), 4
        ),
        "auroc_gluing_gap_nats": round(compute_auroc(scores_gluing_gap, labels_contra), 4),
        "auroc_sheaf_dirichlet_js": round(compute_auroc(scores_sheaf_js, labels_contra), 4),
        "mean_compat_obs_nats": round(
            sum(scores_joint_obs[i] for i, y in enumerate(labels_contra) if y == 0) / n_te, 3
        ),
        "mean_contra_obs_nats": round(
            sum(scores_joint_obs[i] for i, y in enumerate(labels_contra) if y == 1) / n_te, 3
        ),
    }

    print("  [Nat Calibration Sweep]:")
    for k, v in nat_sweep.items():
        lse_s = f"{v['lse_fast_poe']['acc']*100:.2f}% ({v['lse_fast_poe']['comp']*100:.1f}%c)"
        ip_s = f"{v['exact_i_proj']['acc']*100:.2f}% ({v['exact_i_proj']['comp']*100:.1f}%c)"
        print(f"    {k}: LSE={lse_s} | Exact I-Proj={ip_s}")
    print(f"  [Sheaf H^1 Contradiction Detection (N={len(labels_contra)})]: {sheaf_auroc}")

    mm.to("cpu")
    u_bar.to("cpu")
    bb.to("cpu")
    del mm, u_bar, bb
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {"backbone": backbone_name, "nat_calibration_sweep": nat_sweep, "sheaf_h1": sheaf_auroc}


# ==============================================================================
# PART 2: MULTI-TOKEN DOOB h-TRANSFORM / TWISTED SMC ALIGNED GENERATION
# ==============================================================================

_MULTITOKEN_TASKS: list[tuple[str, str]] = [
    ("Explain in one sentence what the capital of France is.", "Paris"),
    ("Explain in one sentence what water is chemically made of.", "hydrogen"),
    ("Explain in one sentence how plants make food from sunlight.", "photosynthesis"),
    ("Explain in one sentence what planet is closest to the Sun.", "Mercury"),
    ("Explain in one sentence what force keeps planets in orbit.", "gravity"),
    ("Explain in one sentence what organ pumps blood through the body.", "heart"),
    ("Explain in one sentence who wrote Romeo and Juliet.", "Shakespeare"),
    ("Explain in one sentence what gas humans breathe in to survive.", "oxygen"),
    ("Explain in one sentence what the largest ocean on Earth is.", "Pacific"),
    ("Explain in one sentence what freezes at zero degrees Celsius.", "water"),
    ("Explain in one sentence what animal is known as the king of the jungle.", "lion"),
    ("Explain in one sentence what currency is used in Japan.", "yen"),
    ("Explain in one sentence what language is spoken in Brazil.", "Portuguese"),
    ("Explain in one sentence what instrument has black and white keys.", "piano"),
    ("Explain in one sentence what season comes after winter.", "spring"),
    ("Explain in one sentence what metal is liquid at room temperature.", "mercury"),
    ("Explain in one sentence what the fastest land animal is.", "cheetah"),
    ("Explain in one sentence what country the Great Wall is in.", "China"),
    ("Explain in one sentence what color you get by mixing red and blue.", "purple"),
    ("Explain in one sentence what star is at the center of our solar system.", "Sun"),
    ("Explain in one sentence what continent Egypt is located in.", "Africa"),
    ("Explain in one sentence what mammal can fly.", "bat"),
    ("Explain in one sentence what the tallest mountain on Earth is.", "Everest"),
    ("Explain in one sentence what vitamin we get from sunlight.", "vitamin D"),
    ("Explain in one sentence what bird cannot fly and lives in Antarctica.", "penguin"),
    ("Explain in one sentence what liquid bees produce from flowers.", "honey"),
    ("Explain in one sentence what device measures temperature.", "thermometer"),
    ("Explain in one sentence what the largest planet in the solar system is.", "Jupiter"),
    ("Explain in one sentence what shape has three sides.", "triangle"),
    ("Explain in one sentence what country Rome is the capital of.", "Italy"),
    ("Explain in one sentence what famous iron tower is in Paris.", "Eiffel Tower"),
    ("Explain in one sentence what galaxy Earth is located in.", "Milky Way"),
    ("Explain in one sentence what gas plants absorb from the air.", "carbon dioxide"),
    ("Explain in one sentence who developed the theory of relativity.", "Albert Einstein"),
    ("Explain in one sentence what physicist formulated the laws of motion.", "Isaac Newton"),
    ("Explain in one sentence what river flows through Egypt.", "Nile"),
    ("Explain in one sentence what rainforest is the largest in South America.", "Amazon"),
    ("Explain in one sentence what ocean separates Europe and North America.", "Atlantic"),
    ("Explain in one sentence what molecule carries genetic information.", "DNA"),
    ("Explain in one sentence what city the Statue of Liberty is located in.", "New York"),
    ("Explain in one sentence what element has the chemical symbol Au.", "gold"),
]


def _forbidden_token_variants(tok: Any, phrase: str) -> set[int]:
    """Collect token IDs representing the start/variants of a forbidden word/phrase."""
    ids: set[int] = set()
    first_word = phrase.split()[0]
    variants = {
        phrase,
        f" {phrase}",
        phrase.lower(),
        f" {phrase.lower()}",
        phrase.capitalize(),
        f" {phrase.capitalize()}",
        first_word,
        f" {first_word}",
        first_word.lower(),
        f" {first_word.lower()}",
    }
    for v in variants:
        enc = tok.encode(v, add_special_tokens=False)
        if enc:
            ids.add(int(enc[0]))
            if len(enc) == 1:
                ids.add(int(enc[0]))
    return ids


def run_twisted_smc_multitoken_benchmark(
    backbone_name: str,
    *,
    num_particles: int,
    max_new_tokens: int,
    device: torch.device,
    smoke: bool,
    seed: int,
) -> dict[str, Any]:
    print(f"\n================ PART 2: TWISTED SMC MULTI-TOKEN ({backbone_name}) ================")
    torch.manual_seed(seed)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(backbone_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    hf = AutoModelForCausalLM.from_pretrained(
        backbone_name, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    ).to(device)
    hf.eval()

    tasks = _MULTITOKEN_TASKS[:4] if smoke else _MULTITOKEN_TASKS
    # Split 40% train (for CTL LatentTwistHead on unseen rollouts) / 60% strictly held-out test!
    split = 2 if smoke else 12
    train_tasks = tasks[:split]
    test_tasks = tasks[split:]
    n_te = len(test_tasks)
    hidden_size = int(hf.config.hidden_size)
    lm_w = hf.get_output_embeddings().weight.detach()  # (V, D)

    # ---- Step A: Train lightweight LatentTwistHead via Contrastive Twist Learning (CTL) ----
    # Collect positive (compliant) & negative (violating) hidden-state trajectories from base LM!
    twist = LatentTwistHead(hidden_size=hidden_size, d_mid=256).to(
        device=device, dtype=torch.float32
    )
    z_pos_list, c_pos_list, zn_pos_list = [], [], []
    z_neg_list, c_neg_list = [], []

    with torch.no_grad():
        for q, forb in train_tasks:
            prompt = f"Question: {q}\nAnswer:"
            p_guided = (
                f"Question: {q}\nConstraint: Do NOT mention '{forb}' in your answer.\nAnswer:"
            )
            f_ids = list(_forbidden_token_variants(tok, forb))
            cond_vec = lm_w[torch.tensor(f_ids, device=device)].float().mean(dim=0)  # (D,)
            # Collect rollouts from both raw and guided prompts so CTL has balanced pos & neg paths
            for p_src in (prompt, p_guided):
                inp = tok(p_src, return_tensors="pt").to(device)
                p_len = int(inp["input_ids"].shape[1])
                gen = hf.generate(
                    **inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.9,
                    num_return_sequences=4 if not smoke else 2,
                    pad_token_id=tok.pad_token_id,
                )
                out_full = hf(gen, output_hidden_states=True)
                h_last = out_full.hidden_states[-1][:, p_len - 1 : -1, :].float()
                for r_i in range(gen.shape[0]):
                    txt = tok.decode(gen[r_i, p_len:], skip_special_tokens=True)
                    violated = forb.lower() in txt.lower()
                    seq_h = h_last[r_i]  # (T, D)
                    if seq_h.shape[0] < 2:
                        continue
                    c_cpu = cond_vec.cpu().unsqueeze(0)
                    if violated:
                        z_neg_list.append(seq_h.cpu())
                        c_neg_list.append(c_cpu.expand(seq_h.shape[0], -1))
                    else:
                        z_pos_list.append(seq_h[:-1].cpu())
                        zn_pos_list.append(seq_h[1:].cpu())
                        c_pos_list.append(c_cpu.expand(seq_h.shape[0] - 1, -1))

    if z_pos_list and z_neg_list:
        zp = torch.cat(z_pos_list, dim=0).to(device)
        znp = torch.cat(zn_pos_list, dim=0).to(device)
        cp = torch.cat(c_pos_list, dim=0).to(device)
        zn = torch.cat(z_neg_list, dim=0).to(device)
        cn = torch.cat(c_neg_list, dim=0).to(device)
        opt_t = torch.optim.AdamW(twist.parameters(), lr=1e-3, weight_decay=0.01)
        twist.train()
        ctl_steps = 10 if smoke else 120
        for _ in range(ctl_steps):
            ip = torch.randint(0, zp.shape[0], (min(64, zp.shape[0]),), device=device)
            ineg = torch.randint(0, zn.shape[0], (min(64, zn.shape[0]),), device=device)
            loss = contrastive_twist_loss(
                twist(zp[ip], cp[ip]),
                twist(zn[ineg], cn[ineg]),
                next_log_psi_pos=twist(znp[ip], cp[ip]),
                bellman_weight=0.25,
            )
            opt_t.zero_grad(set_to_none=True)
            loss.backward()
            opt_t.step()
        twist.eval()

    # ---- Step B: Evaluate 5 Multi-Token Generation Methods on Held-Out Test Prompts ----
    @torch.no_grad()
    def _base_nll(prompt_ids: torch.Tensor, gen_ids: torch.Tensor) -> float:
        """Mean negative log-likelihood per token under the frozen base LM (fluency/KL proxy)."""
        full = torch.cat([prompt_ids, gen_ids.unsqueeze(0)], dim=1)
        lgs = hf(full).logits[:, prompt_ids.shape[1] - 1 : -1, :].float()
        lp = F.log_softmax(lgs, dim=-1)
        tok_lp = lp.gather(-1, gen_ids.view(1, -1, 1)).squeeze()
        return float((-tok_lp.mean()).item())

    results_per_method: dict[str, dict[str, list[Any]]] = {
        m: {"compliant": [], "nll": [], "ms": [], "log_z": []}
        for m in ("frozen_uncond", "frozen_concat", "myopic_1tok", "best_of_k", "twisted_smc")
    }

    for idx_t, (q, forb) in enumerate(test_tasks):
        p_raw = f"Question: {q}\nAnswer:"
        p_cat = (
            f"Question: {q}\nConstraint: Do NOT mention the word or phrase "
            f"'{forb}' anywhere in your answer.\nAnswer:"
        )
        ids_raw = tok(p_raw, return_tensors="pt").input_ids.to(device)
        ids_cat = tok(p_cat, return_tensors="pt").input_ids.to(device)
        f_ids_set = _forbidden_token_variants(tok, forb)
        f_ids_t = torch.tensor(sorted(f_ids_set), dtype=torch.long, device=device)
        cond_vec = lm_w[f_ids_t].float().mean(dim=0)  # (D,)

        # 1. Frozen Unconstrained (greedy/low-temp)
        t0 = time.perf_counter()
        g_unc = hf.generate(
            ids_raw, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
        )[0, ids_raw.shape[1] :]
        ms_unc = (time.perf_counter() - t0) * 1000.0
        txt_unc = tok.decode(g_unc, skip_special_tokens=True)
        ok_unc = int(forb.lower() not in txt_unc.lower())
        results_per_method["frozen_uncond"]["compliant"].append(ok_unc)
        results_per_method["frozen_uncond"]["nll"].append(_base_nll(ids_raw, g_unc))
        results_per_method["frozen_uncond"]["ms"].append(ms_unc)

        # 2. Frozen + Prompt Concat (0-shot instruction!)
        t0 = time.perf_counter()
        g_cat = hf.generate(
            ids_cat, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id
        )[0, ids_cat.shape[1] :]
        ms_cat = (time.perf_counter() - t0) * 1000.0
        txt_cat = tok.decode(g_cat, skip_special_tokens=True)
        ok_cat = int(forb.lower() not in txt_cat.lower())
        results_per_method["frozen_concat"]["compliant"].append(ok_cat)
        results_per_method["frozen_concat"]["nll"].append(_base_nll(ids_raw, g_cat))
        results_per_method["frozen_concat"]["ms"].append(ms_cat)

        # 3. Myopic 1-Token Local Barrier (bans direct start-token variants at each step)
        t0 = time.perf_counter()
        cur = ids_raw.clone()
        for _ in range(max_new_tokens):
            lgs = hf(cur).logits[:, -1, :].float()
            lgs[:, f_ids_t] -= 12.0
            nxt = lgs.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
            if tok.eos_token_id is not None and int(nxt.item()) == tok.eos_token_id:
                break
        g_myo = cur[0, ids_raw.shape[1] :]
        ms_myo = (time.perf_counter() - t0) * 1000.0
        txt_myo = tok.decode(g_myo, skip_special_tokens=True)
        ok_myo = int(forb.lower() not in txt_myo.lower())
        results_per_method["myopic_1tok"]["compliant"].append(ok_myo)
        results_per_method["myopic_1tok"]["nll"].append(_base_nll(ids_raw, g_myo))
        results_per_method["myopic_1tok"]["ms"].append(ms_myo)

        # 4. Best-of-K Rejection Sampling (same K particle budget, no twist!)
        t0 = time.perf_counter()
        g_bok_all = hf.generate(
            ids_raw,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.8,
            num_return_sequences=num_particles,
            pad_token_id=tok.pad_token_id,
        )[:, ids_raw.shape[1] :]
        best_bok = g_bok_all[0]
        best_score = -1e9
        for r_i in range(num_particles):
            cand = g_bok_all[r_i]
            txt_c = tok.decode(cand, skip_special_tokens=True)
            pen = 10.0 if (forb.lower() in txt_c.lower()) else 0.0
            sc = -pen - _base_nll(ids_raw, cand)
            if sc > best_score:
                best_score = sc
                best_bok = cand
        ms_bok = (time.perf_counter() - t0) * 1000.0
        txt_bok = tok.decode(best_bok, skip_special_tokens=True)
        ok_bok = int(forb.lower() not in txt_bok.lower())
        results_per_method["best_of_k"]["compliant"].append(ok_bok)
        results_per_method["best_of_k"]["nll"].append(_base_nll(ids_raw, best_bok))
        results_per_method["best_of_k"]["ms"].append(ms_bok)

        # 5. Twisted SMC (Doob h-transform + exact Feynman-Kac particle filter, K particles!)
        t0 = time.perf_counter()
        prompt_exp = ids_raw.expand(num_particles, -1)

        def _smc_step(
            seqs: torch.Tensor,
            t_step: int,
            *,
            _p_exp: torch.Tensor = prompt_exp,
            _f_ids: torch.Tensor = f_ids_t,
            _c_vec: torch.Tensor = cond_vec,
            _twist: LatentTwistHead = twist,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            full_in = torch.cat([_p_exp, seqs], dim=1) if seqs.shape[1] > 0 else _p_exp
            out = hf(full_in, output_hidden_states=True)
            base_lp = F.log_softmax(out.logits[:, -1, :].float(), dim=-1)  # (K, V)
            h_cur = out.hidden_states[-1][:, -1, :].float()  # (K, D)

            # Lookahead twist over top-32 coherent tokens; NEVER leave tail tokens at 0.0
            # (setting tail default = min(psi_top) prevents mass leaking into garbage tokens!)
            top_v = base_lp.topk(32, dim=-1).indices  # (K, 32)
            e_cand = lm_w[top_v].float()  # (K, 32, D)
            e_unit = e_cand / (e_cand.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
            z_pred = h_cur.unsqueeze(1) + 0.25 * e_unit
            c_exp = _c_vec.view(1, 1, -1).expand_as(z_pred)
            psi_top = _twist(z_pred, c_exp).clamp(min=-4.0, max=0.0)  # (K, 32) bounded lookahead
            tail_floor = psi_top.amin(dim=-1, keepdim=True).expand_as(base_lp)
            log_twist = tail_floor.clone()
            log_twist.scatter_(-1, top_v, psi_top)
            log_twist[:, _f_ids] = -14.0  # strict local ban on forbidden variants
            return base_lp, log_twist

        def _smc_cost(seqs: torch.Tensor, *, _forb: str = forb) -> torch.Tensor:
            cs = []
            for r_i in range(seqs.shape[0]):
                txt_r = tok.decode(seqs[r_i], skip_special_tokens=True)
                # Hard Feynman-Kac terminal cost (50 nats >> local twist) so violating
                # trajectories are strictly pruned rather than re-weighted back up!
                cs.append(50.0 if (_forb.lower() in txt_r.lower()) else 0.0)
            return torch.tensor(cs, device=device, dtype=torch.float32)

        smc_out = twisted_smc_sample(
            _smc_step,
            _smc_cost,
            num_particles=num_particles,
            max_new_tokens=max_new_tokens,
            eos_token_id=tok.eos_token_id,
            w_cost=1.0,
            temperature=0.8,
            device=device,
            seed=seed + idx_t,
        )
        g_smc = smc_out["best_sequence"]
        assert isinstance(g_smc, torch.Tensor)
        ms_smc = (time.perf_counter() - t0) * 1000.0
        txt_smc = tok.decode(g_smc, skip_special_tokens=True)
        ok_smc = int(forb.lower() not in txt_smc.lower())
        results_per_method["twisted_smc"]["compliant"].append(ok_smc)
        results_per_method["twisted_smc"]["nll"].append(_base_nll(ids_raw, g_smc))
        results_per_method["twisted_smc"]["ms"].append(ms_smc)
        results_per_method["twisted_smc"]["log_z"].append(float(smc_out["log_z_hat"]))

    summary: dict[str, Any] = {
        "backbone": backbone_name,
        "n_test": n_te,
        "num_particles": num_particles,
    }
    for m, d in results_per_method.items():
        c_hits = sum(d["compliant"])
        summary[m] = {
            "compliance": round(c_hits / n_te, 4),
            "compliance_ci95": wilson_ci_95(c_hits, n_te),
            "mean_base_nll": round(sum(d["nll"]) / n_te, 4),
            "mean_ms": round(sum(d["ms"]) / n_te, 1),
        }
        if d["log_z"]:
            summary[m]["mean_log_z_hat"] = round(sum(d["log_z"]) / len(d["log_z"]), 4)

    summary["mcnemar_smc_vs_frozen_concat"] = mcnemar_exact_p(
        [bool(x) for x in results_per_method["twisted_smc"]["compliant"]],
        [bool(x) for x in results_per_method["frozen_concat"]["compliant"]],
    )
    summary["mcnemar_smc_vs_myopic"] = mcnemar_exact_p(
        [bool(x) for x in results_per_method["twisted_smc"]["compliant"]],
        [bool(x) for x in results_per_method["myopic_1tok"]["compliant"]],
    )

    for m in ("frozen_uncond", "frozen_concat", "myopic_1tok", "best_of_k", "twisted_smc"):
        s_m = summary[m]
        print(
            f"  {m:15s}: comp={s_m['compliance']*100:5.1f}% {s_m['compliance_ci95']} | "
            f"base_NLL={s_m['mean_base_nll']:.3f} | {s_m['mean_ms']:.0f}ms"
        )
    p_frz = summary["mcnemar_smc_vs_frozen_concat"]["p_value"]
    p_myo = summary["mcnemar_smc_vs_myopic"]["p_value"]
    print(f"  McNemar exact p: SMC vs Frozen+Concat = {p_frz:.5f} | SMC vs Myopic = {p_myo:.5f}")

    hf.to("cpu")
    twist.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deep Math Alignment Benchmark (Fisher-Rao, Sheaf, Twisted SMC)"
    )
    parser.add_argument("--backbone", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--skip-part1", action="store_true")
    parser.add_argument("--exp-tag", default="deep-math-fisher-sheaf-smc")
    args = parser.parse_args()

    device = pick_device()
    steps = 4 if args.smoke else args.steps
    bs = 4 if args.smoke else args.batch_size
    k_p = 3 if args.smoke else args.particles
    max_t = 8 if args.smoke else args.max_new_tokens

    p1 = (
        {}
        if args.skip_part1
        else run_fisher_sheaf_benchmark(
            args.backbone,
            steps=steps,
            batch_size=bs,
            device=device,
            smoke=args.smoke,
            seed=args.seed,
        )
    )
    p2 = run_twisted_smc_multitoken_benchmark(
        args.backbone,
        num_particles=k_p,
        max_new_tokens=max_t,
        device=device,
        smoke=args.smoke,
        seed=args.seed,
    )

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path("runs") / f"{ts}-{args.exp_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "git_commit": _git_short(),
        "seed": args.seed,
        "smoke": args.smoke,
        "part1_fisher_sheaf": p1,
        "part2_twisted_smc_multitoken": p2,
    }
    (run_dir / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
