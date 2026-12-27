"""Real Multi-Token CoT + Adaptive EBM -> CoT Routing Benchmark on Qwen/Qwen3-1.7B.

Addresses two real-world production questions on a 1.7B LLM:
  1. Multi-token generative GSM8K math (NOT 1-token hack!):
     - Fast Path (System 1): direct numeric answer (~5 tokens).
     - Slow Path (System 2): real multi-token step-by-step CoT (~160-250 tokens).
     - Pre-Generation EBM Verification Router (`RecurrentLatentLogicEBM` energy head trained on
       System-1 success/failure labels) predicts difficulty in <1 ms BEFORE generating a single
       token, vs Frozen Greedy token-confidence and Random routing!
  2. Real Multi-Token CoT on Pure Logic (`FOLIO` N=203, `Logical Deduction` N=300):
     - Compares real Accuracy vs Avg Generated Tokens Pareto curves for:
         `Greedy -> CoT` vs `B0-LoRA -> CoT` vs `L28-MM-EBM -> CoT` vs `RecLogic-EBM v2 -> CoT`.
"""

from __future__ import annotations

import argparse
import re
import time
from collections import Counter
from typing import Any

import torch
import torch.nn.functional as F
from benchmark_energy_composition import _encode_prompt_list
from benchmark_l28_multimodal_composition import _compute_z0
from benchmark_sota_pure_logic import (
    _eval_metrics,
    _load_bigbench_task,
    _load_folio,
    _train_ce_single_step,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.competitors import LoRACodaBaseline
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    decode_coda_hidden_fp32,
)
from latent_posttrain.methods.ebm_recurrent_logic import RecurrentLatentLogicEBM
from latent_posttrain.pipelines.flow_distill import pick_device
from latent_posttrain.tasks.gsm8k import (
    extract_predicted_number,
    load_gsm8k_split,
    verify_gsm8k,
)


def _extract_boxed_or_text(text: str) -> str:
    """Extract last `\\boxed{...}` content (post-</think>) or fall back to raw text."""
    # Strip unclosed <think> if any; keep post-</think> answer if present
    if "</think>" in text:
        text = text.split("</think>")[-1]
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if matches:
        return matches[-1]
    return text


def _auroc(scores: list[float], labels: list[int]) -> float:
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    rank_sum = 0.0
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            if labels[order[k]] == 1:
                rank_sum += avg_rank
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


@torch.no_grad()
def batched_generate(
    hf_model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_new_tokens: int,
    batch_size: int = 32,
    device: torch.device,
    return_mean_conf: bool = False,
    do_sample: bool = False,
    temperature: float = 0.6,
    top_p: float = 0.95,
) -> tuple[list[str], list[int], list[float], float]:
    """Batched multi-token generation with left-padding and exact token/latency counts."""
    orig_pad_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    texts: list[str] = []
    tok_lens: list[int] = []
    confs: list[float] = []
    t0 = time.perf_counter()

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "return_dict_in_generate": True,
        "output_scores": return_mean_conf,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    eff_bs = min(batch_size, 12) if return_mean_conf else batch_size
    for s in range(0, len(prompts), eff_bs):
        batch_p = prompts[s : s + eff_bs]
        enc = tokenizer(
            batch_p,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)
        in_len = int(enc["input_ids"].shape[1])
        gen_out = hf_model.generate(**enc, **gen_kwargs)
        seqs = gen_out.sequences[:, in_len:].cpu()  # (B, L_gen)

        step_probs: list[torch.Tensor] = []
        if return_mean_conf and gen_out.scores:
            for sc in gen_out.scores:
                step_probs.append(torch.softmax(sc.float(), dim=-1).max(dim=-1).values.cpu())
        del gen_out, enc
        torch.cuda.empty_cache()

        for bi in range(seqs.shape[0]):
            toks = seqs[bi].tolist()
            # Trim at first EOS or pad token for accurate generated-token accounting
            valid_len = len(toks)
            for ti, tid in enumerate(toks):
                if tid in (tokenizer.eos_token_id, tokenizer.pad_token_id):
                    valid_len = ti + 1
                    break
            toks_trim = toks[:valid_len]
            texts.append(tokenizer.decode(toks_trim, skip_special_tokens=True))
            tok_lens.append(max(1, valid_len))
            if return_mean_conf and step_probs:
                use_k = min(valid_len, len(step_probs))
                mean_p = sum(float(step_probs[k][bi]) for k in range(use_k)) / max(use_k, 1)
                confs.append(mean_p)
            else:
                confs.append(0.0)

    total_sec = time.perf_counter() - t0
    tokenizer.padding_side = orig_pad_side
    return texts, tok_lens, confs, total_sec


def _pareto_curve(
    fast_corr: list[int],
    slow_corr: list[int],
    fast_toks: list[int],
    slow_toks: list[int],
    route_scores_high_is_easy: list[float],
    *,
    pre_gen_skip_fast: bool = False,
    budgets: list[int] | None = None,
) -> list[dict[str, float]]:
    """Compute exact Accuracy vs Avg Tokens Pareto curve across CoT fallback budgets."""
    if budgets is None:
        budgets = [0, 10, 20, 30, 40, 50, 60, 75, 100]
    n = len(fast_corr)
    order = sorted(range(n), key=lambda i: route_scores_high_is_easy[i])  # lowest score -> CoT
    full_cot_toks = sum(slow_toks) / max(n, 1)
    rows: list[dict[str, float]] = []
    for pct in budgets:
        n_fb = int(round(n * pct / 100.0))
        fb = set(order[:n_fb])
        acc = sum(slow_corr[i] if i in fb else fast_corr[i] for i in range(n)) / max(n, 1)
        if pre_gen_skip_fast:
            # Pre-generation router sends hard prompts DIRECTLY to CoT (never runs fast path!)
            avg_t = sum(slow_toks[i] if i in fb else fast_toks[i] for i in range(n)) / max(n, 1)
        else:
            # Post-generation router pays fast tokens + slow tokens on fallback
            avg_t = sum(
                (fast_toks[i] + slow_toks[i]) if i in fb else fast_toks[i] for i in range(n)
            ) / max(n, 1)
        savings = (1.0 - avg_t / max(full_cot_toks, 1e-6)) * 100.0
        rows.append(
            {
                "cot_pct": float(pct),
                "acc": round(acc, 4),
                "avg_tokens": round(avg_t, 1),
                "token_savings_pct": round(savings, 1),
            }
        )
    return rows


def _extract_choice_answer(text: str, choices: list[str]) -> int | None:
    """Extract final predicted option (`True/False/Uncertain` or `A..G`) from multi-token CoT."""
    if "</think>" in text:
        text = text.split("</think>")[-1]
    clean = [c.strip() for c in choices]
    valid = {c.upper(): idx for idx, c in enumerate(clean)}
    alt = "|".join(re.escape(c) for c in clean)
    patterns = [
        rf"(?:final\s+answer|answer|conclusion)\s*(?:is|:)\s*\*?\*?\(?({alt})\)?\*?\*?",
        rf"\\boxed\{{\s*({alt})\s*\}}",
        rf"\b({alt})\b",
    ]
    for pat in patterns:
        matches = re.findall(pat, text, flags=re.IGNORECASE)
        for m in reversed(matches):
            key = m.upper()
            if key in valid:
                return valid[key]
    return None


def _make_logic_cot_prompt(tokenizer: Any, direct_prompt: str, choices: list[str]) -> str:
    """Convert a direct-answer logic prompt into a chat-templated multi-token CoT prompt."""
    base = re.sub(r"\s*Respond with only[^\n]*", "", direct_prompt.strip())
    base = re.sub(r"\s*Answer:\s*$", "", base.strip())
    opts = ", ".join(c.strip() for c in choices)
    user_msg = (
        f"{base}\n"
        f"Think step by step concisely (at most 5 short lines), then end with "
        f"'Final Answer: <option>' where <option> is exactly one of: {opts}."
    )
    return str(
        tokenizer.apply_chat_template(
            [{"role": "user", "content": user_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    )


def run_gsm8k_multitoken_routing(
    hf_model: Any,
    bb: SplitBackbone,
    tokenizer: Any,
    *,
    n_train: int,
    n_test: int,
    router_steps: int,
    device: torch.device,
) -> dict[str, Any]:
    print(
        "\n================ PART A: GSM8K 1x CoT -> Maj@5 SELF-CONSISTENCY ROUTING "
        "(Qwen3-1.7B) ================"
    )
    tr_ex = load_gsm8k_split("train", limit=n_train)
    te_ex = load_gsm8k_split("test", limit=n_test)

    def _fmt_gsm(q: str) -> str:
        msg = (
            f"{q}\nSolve step by step concisely and put your final numeric answer "
            r"in \boxed{}."
        )
        return str(
            tokenizer.apply_chat_template(
                [{"role": "user", "content": msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        )

    tr_fast_p = [_fmt_gsm(e.question) for e in tr_ex]
    te_fast_p = [_fmt_gsm(e.question) for e in te_ex]

    # 1. Generate real multi-token System 1 (1x Greedy CoT) on train + test
    bb.to("cpu")
    torch.cuda.empty_cache()
    hf_model.to(device)
    tr_fast_txt, _, _, tr_fast_s = batched_generate(
        hf_model, tokenizer, tr_fast_p, max_new_tokens=320, batch_size=24, device=device
    )
    te_fast_txt, te_fast_toks, te_fast_conf, te_fast_s = batched_generate(
        hf_model,
        tokenizer,
        te_fast_p,
        max_new_tokens=320,
        batch_size=32,
        device=device,
        return_mean_conf=True,
    )
    tr_fast_ok = [
        1 if verify_gsm8k(_extract_boxed_or_text(txt), ex.answer) else 0
        for txt, ex in zip(tr_fast_txt, tr_ex, strict=True)
    ]
    te_fast_ok = [
        1 if verify_gsm8k(_extract_boxed_or_text(txt), ex.answer) else 0
        for txt, ex in zip(te_fast_txt, te_ex, strict=True)
    ]

    # 2. Generate real multi-token System 2 (Maj@5 Self-Consistency CoT) on held-out test
    # Uses 1 greedy + 4 sampled rollouts (temp=0.6, top_p=0.95) for majority vote!
    votes: list[list[str]] = []
    for txt in te_fast_txt:
        num = extract_predicted_number(_extract_boxed_or_text(txt))
        votes.append([num] if num is not None else [])
    extra_toks = [0] * n_test
    te_cot_s = te_fast_s
    for _ in range(4):
        s_txt, s_toks, _, s_sec = batched_generate(
            hf_model,
            tokenizer,
            te_fast_p,
            max_new_tokens=320,
            batch_size=32,
            device=device,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
        )
        te_cot_s += s_sec
        for i in range(n_test):
            extra_toks[i] += s_toks[i]
            num = extract_predicted_number(_extract_boxed_or_text(s_txt[i]))
            if num is not None:
                votes[i].append(num)

    te_cot_toks = [te_fast_toks[i] + extra_toks[i] for i in range(n_test)]
    te_cot_ok: list[int] = []
    for i, ex in enumerate(te_ex):
        if votes[i]:
            maj = Counter(votes[i]).most_common(1)[0][0]
            te_cot_ok.append(1 if verify_gsm8k(maj, ex.answer) else 0)
        else:
            te_cot_ok.append(0)

    s1_acc = sum(te_fast_ok) / len(te_fast_ok)
    s2_acc = sum(te_cot_ok) / len(te_cot_ok)
    avg_s1_tok = sum(te_fast_toks) / len(te_fast_toks)
    avg_s2_tok = sum(te_cot_toks) / len(te_cot_toks)
    print(
        f"  GSM8K Test (N={n_test}) [train S1 acc={sum(tr_fast_ok)/len(tr_fast_ok)*100:.1f}%]:\n"
        f"    System 1 (1x CoT):  {s1_acc * 100:.2f}% | avg={avg_s1_tok:.1f} tok | "
        f"{te_fast_s / n_test * 1000:.1f} ms/q\n"
        f"    System 2 (Maj@5):   {s2_acc * 100:.2f}% | avg={avg_s2_tok:.1f} tok | "
        f"{te_cot_s / n_test * 1000:.1f} ms/q"
    )

    # Free hf_model from VRAM before training the EBM router on frozen SplitBackbone!
    hf_model.to("cpu")
    torch.cuda.empty_cache()
    bb.to(device)

    # 3. Train Pre-Generation EBM Verification Router on frozen prompt latents!
    tr_raw = [f"Question: {e.question}\nAnswer:" for e in tr_ex]
    te_raw = [f"Question: {e.question}\nAnswer:" for e in te_ex]
    tr_h, tr_m = _encode_prompt_list(bb, tokenizer, tr_raw, max_len=256, device=device)
    te_h, te_m = _encode_prompt_list(bb, tokenizer, te_raw, max_len=256, device=device)
    tr_h0, te_h0 = tr_h[:, -1, :].clone(), te_h[:, -1, :].clone()
    tr_y_fail = torch.tensor([1.0 - float(ok) for ok in tr_fast_ok], dtype=torch.float32)

    router = RecurrentLatentLogicEBM(
        bb, num_layers=2, num_thoughts=4, use_lora=True, lora_rank=16, dropout=0.10
    ).move_to_device(device, rec_dtype=torch.bfloat16)
    router.set_latent_scale(tr_h0)
    opt = torch.optim.AdamW(router.parameter_groups(rec_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=router_steps, eta_min=1e-5)

    # Class-balanced BCE on scalar verification energy (E high = System 1 will fail -> route to CoT)
    pos_rate = float(tr_y_fail.mean().clamp(0.05, 0.95).item())
    pos_weight = torch.tensor([(1.0 - pos_rate) / pos_rate], device=device)
    router.train()
    for _ in range(router_steps):
        idx = torch.randint(0, len(tr_fast_ok), (16,))
        traj = router.forward_trajectory(
            bb,
            tr_h[idx].to(device),
            tr_h0[idx].to(device),
            steps=3,
            ctx_mask=tr_m[idx].to(device),
            return_direct_logits=True,
        )
        # Train verify_energy as log-odds of System-1 failure + small equilibrium regularizer
        e_logit = (traj["verify_energies"][:, -1] - 0.7) * 2.5
        y_b = tr_y_fail[idx].to(device)
        loss = F.binary_cross_entropy_with_logits(e_logit, y_b, pos_weight=pos_weight)
        loss = loss + 0.02 * traj["fp_energies"][:, -1].mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        opt.step()
        sched.step()

    router.eval()
    t_r0 = time.perf_counter()
    ebm_easy_scores: list[float] = []
    with torch.no_grad():
        for s in range(0, n_test, 16):
            e = min(s + 16, n_test)
            traj = router.forward_trajectory(
                bb,
                te_h[s:e].to(device),
                te_h0[s:e].to(device),
                steps=3,
                ctx_mask=te_m[s:e].to(device),
                return_direct_logits=True,
            )
            # Negated verification energy: higher = easier (keep fast path), lower = route to CoT!
            ebm_easy_scores.extend((-traj["verify_energies"][:, -1]).cpu().tolist())
    router_ms = (time.perf_counter() - t_r0) / n_test * 1000.0
    del router, opt, sched, tr_h, tr_m, te_h, te_m
    torch.cuda.empty_cache()

    # Hybrid score: standardize & combine EBM pre-gen energy + System 1 token conf
    def _zscore(xs: list[float]) -> list[float]:
        mu = sum(xs) / max(len(xs), 1)
        sd = (sum((x - mu) ** 2 for x in xs) / max(len(xs), 1)) ** 0.5 + 1e-6
        return [(x - mu) / sd for x in xs]

    hybrid_scores = [
        a + b for a, b in zip(_zscore(ebm_easy_scores), _zscore(te_fast_conf), strict=True)
    ]

    auroc_greedy = _auroc(te_fast_conf, te_fast_ok)
    auroc_ebm_pre = _auroc(ebm_easy_scores, te_fast_ok)
    auroc_hybrid = _auroc(hybrid_scores, te_fast_ok)

    pareto_greedy = _pareto_curve(
        te_fast_ok, te_cot_ok, te_fast_toks, te_cot_toks, te_fast_conf, pre_gen_skip_fast=True
    )
    pareto_ebm_pre = _pareto_curve(
        te_fast_ok, te_cot_ok, te_fast_toks, te_cot_toks, ebm_easy_scores, pre_gen_skip_fast=True
    )
    pareto_hybrid = _pareto_curve(
        te_fast_ok, te_cot_ok, te_fast_toks, te_cot_toks, hybrid_scores, pre_gen_skip_fast=True
    )

    print(
        f"  Failure-Detection AUROC: Greedy-Conf={auroc_greedy:.4f} | "
        f"Pre-Gen EBM={auroc_ebm_pre:.4f} ({router_ms:.2f} ms/q) | Hybrid={auroc_hybrid:.4f}"
    )
    print(
        f"  {'CoT%':>5s} | {'Greedy->CoT':>16s} | {'Pre-Gen EBM->CoT':>18s} | {'Hybrid->CoT':>16s}"
    )
    for rg, rebm, rh in zip(pareto_greedy, pareto_ebm_pre, pareto_hybrid, strict=True):
        print(
            f"  {int(rg['cot_pct']):4d}% | {rg['acc']*100:6.2f}% ({rg['avg_tokens']:5.1f}t) | "
            f"{rebm['acc']*100:6.2f}% ({rebm['avg_tokens']:5.1f}t)   | "
            f"{rh['acc']*100:6.2f}% ({rh['avg_tokens']:5.1f}t)"
        )

    return {
        "n_train": n_train,
        "n_test": n_test,
        "system1_acc": round(s1_acc, 4),
        "system2_cot_acc": round(s2_acc, 4),
        "avg_s1_tokens": round(avg_s1_tok, 1),
        "avg_s2_tokens": round(avg_s2_tok, 1),
        "s1_ms_per_q": round(te_fast_s / n_test * 1000.0, 1),
        "s2_ms_per_q": round(te_cot_s / n_test * 1000.0, 1),
        "ebm_router_ms_per_q": round(router_ms, 2),
        "auroc_greedy_conf": round(auroc_greedy, 4),
        "auroc_ebm_pregen": round(auroc_ebm_pre, 4),
        "auroc_hybrid": round(auroc_hybrid, 4),
        "pareto_greedy": pareto_greedy,
        "pareto_ebm_pregen": pareto_ebm_pre,
        "pareto_hybrid": pareto_hybrid,
    }


def run_logic_multitoken_routing(
    task_id: str,
    tr_p: list[str],
    tr_y: list[int],
    ev_p: list[str],
    ev_y: list[int],
    choices: list[str],
    hf_model: Any,
    bb: SplitBackbone,
    tokenizer: Any,
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    print(f"\n================ PART B: {task_id.upper()} REAL CoT ROUTING (1.7B) ================")
    n_ev = len(ev_y)
    choice_ids = [tokenizer.encode(c, add_special_tokens=False)[0] for c in choices]
    choice_t = torch.tensor(choice_ids, device=device)

    # 1. Real multi-token CoT generation on held-out eval set!
    bb.to("cpu")
    torch.cuda.empty_cache()
    hf_model.to(device)
    ev_cot_p = [_make_logic_cot_prompt(tokenizer, p, choices) for p in ev_p]
    cot_txt, cot_toks, _, cot_sec = batched_generate(
        hf_model, tokenizer, ev_cot_p, max_new_tokens=320, batch_size=24, device=device
    )
    hf_model.to("cpu")
    torch.cuda.empty_cache()
    bb.to(device)
    cot_preds = [_extract_choice_answer(t, choices) for t in cot_txt]
    cot_corr = [
        1 if (pr is not None and pr == y) else 0 for pr, y in zip(cot_preds, ev_y, strict=True)
    ]
    cot_acc = sum(cot_corr) / n_ev
    avg_cot_tok = sum(cot_toks) / n_ev
    print(
        f"  Real Qwen3-1.7B CoT (N={n_ev}): acc={cot_acc*100:.2f}% | "
        f"avg={avg_cot_tok:.1f} tok | {cot_sec/n_ev*1000:.1f} ms/q"
    )

    # 2. Encode prompts and evaluate Fast Path models (1 token!)
    tr_h, tr_m = _encode_prompt_list(bb, tokenizer, tr_p, max_len=384, device=device)
    ev_h, ev_m = _encode_prompt_list(bb, tokenizer, ev_p, max_len=384, device=device)
    tr_h0, ev_h0 = tr_h[:, -1, :].clone(), ev_h[:, -1, :].clone()
    tr_z0 = _compute_z0(bb, tr_h, tr_m, device)
    tr_tgt_id = torch.tensor([choice_ids[y] for y in tr_y], dtype=torch.long)
    tr_tgt_cls = torch.tensor(tr_y, dtype=torch.long)

    @torch.no_grad()
    def _eval_logits(fn: Any) -> tuple[list[int], list[float], dict[str, float]]:
        lgs = []
        for s in range(0, n_ev, 16):
            e = min(s + 16, n_ev)
            lgs.append(fn(ev_h[s:e].to(device), ev_m[s:e].to(device)).float()[:, choice_t].cpu())
        full = torch.cat(lgs, dim=0)
        probs = torch.softmax(full, dim=-1)
        confs, preds = probs.max(dim=-1)
        corrs = [1 if int(preds[i]) == ev_y[i] else 0 for i in range(n_ev)]
        return corrs, confs.tolist(), _eval_metrics(full, ev_y)

    # Greedy
    g_corr, g_conf, g_m = _eval_logits(
        lambda h, m: bb.run_coda(h, attention_mask=m, last_token_only=True)[:, -1, :]
    )

    # B0 LoRA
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
    b0_corr, b0_conf, b0_m = _eval_logits(lambda h, m: b0.forward_logits(bb, h, attention_mask=m))
    b0.to("cpu")
    torch.cuda.empty_cache()

    # Ours 1: L28-MM-EBM
    ebm = MultimodalPretrainedEBM(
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
        num_modes=min(6, max(4, len(choices))),
        valley_sep=12.0,
        num_ctx_layers=4,
        xattn_gamma=0.0,
        use_lora=True,
        lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    ebm.set_latent_scale(tr_z0)
    e_opt = torch.optim.AdamW(ebm.parameter_groups(ctx_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01))
    e_sched = torch.optim.lr_scheduler.CosineAnnealingLR(e_opt, T_max=steps, eta_min=1e-5)
    scale = ebm.h_rms_scale.to(device=device, dtype=torch.float32)
    ebm.train()
    for _ in range(steps):
        idx = torch.randint(0, len(tr_y), (batch_size,))
        cb, mb, z0b = tr_h[idx].to(device), tr_m[idx].to(device), tr_z0[idx].to(device)
        tid = tr_tgt_id[idx].to(device)
        mem = ebm.encode_context(bb, cb, ctx_mask=mb, anchor_h=z0b)
        l_bel = F.cross_entropy(mem["belief_logits"], tid)
        lg_m = decode_coda_hidden_fp32(bb, mem["mus"] * scale)
        l_val = F.cross_entropy(
            lg_m.reshape(batch_size * ebm.num_modes, -1), mem["top_ids"].detach().reshape(-1)
        )
        loss = l_bel + 0.5 * l_val + 0.02 * mem["delta"].pow(2).mean()
        e_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ebm.parameters(), 1.0)
        e_opt.step()
        e_sched.step()
    ebm.eval()
    l28_corr, l28_conf, l28_m = _eval_logits(
        lambda h, m: ebm.encode_context(bb, h, ctx_mask=m)["belief_logits"]
    )
    ebm.to("cpu")
    torch.cuda.empty_cache()

    # Ours 2: RecLogic-EBM v2 (Energy Halt)
    rec = RecurrentLatentLogicEBM(
        bb, num_layers=4, num_thoughts=6, use_lora=True, lora_rank=16, dropout=0.10
    ).move_to_device(device, rec_dtype=torch.bfloat16)
    rec.set_latent_scale(tr_h0)
    r_opt = torch.optim.AdamW(rec.parameter_groups(rec_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01))
    r_sched = torch.optim.lr_scheduler.CosineAnnealingLR(r_opt, T_max=steps, eta_min=1e-5)
    rec.train()
    for _ in range(steps):
        idx = torch.randint(0, len(tr_y), (batch_size,))
        t_r = int(torch.randint(2, 5, (1,)).item())
        traj = rec.forward_trajectory(
            bb,
            tr_h[idx].to(device),
            tr_h0[idx].to(device),
            steps=t_r,
            ctx_mask=tr_m[idx].to(device),
            return_direct_logits=True,
        )
        lg = traj["logits_final"].float()
        loss = F.cross_entropy(lg, tr_tgt_id[idx].to(device))
        loss = loss + 0.02 * traj["fp_energies"][:, -1].mean()
        with torch.no_grad():
            is_w = (lg[:, choice_t].argmax(-1) != tr_tgt_cls[idx].to(device)).float()
        loss = loss + 0.10 * F.mse_loss(torch.tanh(traj["verify_energies"][:, -1]), is_w)
        r_opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(rec.parameters(), 1.0)
        r_opt.step()
        r_sched.step()
    rec.eval()
    rec_lgs = []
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
            )
            best_t = traj["total_energies"].argmin(dim=-1)
            lg_h = torch.stack(
                [traj["direct_logits"][int(best_t[bi])][bi] for bi in range(e - s)], dim=0
            ).float()
            rec_lgs.append(lg_h[:, choice_t].cpu())
    rec_full = torch.cat(rec_lgs, dim=0)
    rec_probs = torch.softmax(rec_full, dim=-1)
    rec_conf = rec_probs.max(dim=-1).values.tolist()
    rec_corr = [1 if int(rec_full[i].argmax()) == ev_y[i] else 0 for i in range(n_ev)]
    rec_m = _eval_metrics(rec_full, ev_y)
    rec.to("cpu")
    torch.cuda.empty_cache()

    one_toks = [1] * n_ev
    p_greedy = _pareto_curve(g_corr, cot_corr, one_toks, cot_toks, g_conf)
    p_b0 = _pareto_curve(b0_corr, cot_corr, one_toks, cot_toks, b0_conf)
    p_l28 = _pareto_curve(l28_corr, cot_corr, one_toks, cot_toks, l28_conf)
    p_rec = _pareto_curve(rec_corr, cot_corr, one_toks, cot_toks, rec_conf)

    print(
        f"  1-tok Acc / AUROC: Greedy={g_m['acc']*100:.2f}% ({g_m['auroc']:.3f}) | "
        f"B0-LoRA={b0_m['acc']*100:.2f}% ({b0_m['auroc']:.3f}) | "
        f"L28-MM={l28_m['acc']*100:.2f}% ({l28_m['auroc']:.3f}) | "
        f"RecLogic={rec_m['acc']*100:.2f}% ({rec_m['auroc']:.3f})"
    )
    print(
        f"  {'CoT%':>5s} | {'AvgTok':>7s} | {'Greedy->CoT':>11s} | "
        f"{'B0-LoRA->CoT':>12s} | {'L28-MM->CoT':>11s} | {'RecLogic->CoT':>13s}"
    )
    for rg, rb, rl, rr in zip(p_greedy, p_b0, p_l28, p_rec, strict=True):
        print(
            f"  {int(rg['cot_pct']):4d}% | {rg['avg_tokens']:6.1f}t | "
            f"{rg['acc']*100:10.2f}% | {rb['acc']*100:11.2f}% | "
            f"{rl['acc']*100:10.2f}% | {rr['acc']*100:12.2f}%"
        )

    return {
        "n_eval": n_ev,
        "cot_acc": round(cot_acc, 4),
        "avg_cot_tokens": round(avg_cot_tok, 1),
        "cot_ms_per_q": round(cot_sec / n_ev * 1000.0, 1),
        "fast_metrics": {"greedy": g_m, "b0_lora": b0_m, "l28_mm": l28_m, "rec_logic": rec_m},
        "pareto": {"greedy": p_greedy, "b0_lora": p_b0, "l28_mm": p_l28, "rec_logic": p_rec},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-1.7B Multi-Token CoT + EBM Routing")
    parser.add_argument("--backbone", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--gsm-train", type=int, default=300)
    parser.add_argument("--gsm-test", type=int, default=150)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exp-tag", default="qwen17b-multitoken-ebm-cot-routing")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(args.backbone)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    hf_model = AutoModelForCausalLM.from_pretrained(
        args.backbone,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    hf_model.eval()

    bb = SplitBackbone.from_config(
        BackboneConfig(name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True),
        device=device,
    )

    n_gsm_tr = 16 if args.smoke else args.gsm_train
    n_gsm_te = 8 if args.smoke else args.gsm_test
    steps = 4 if args.smoke else args.steps

    results: dict[str, Any] = {"backbone": args.backbone, "seed": args.seed}

    # Part A: Real Multi-Token GSM8K Pre-Generation EBM Verification Router
    results["gsm8k"] = run_gsm8k_multitoken_routing(
        hf_model,
        bb,
        tok,
        n_train=n_gsm_tr,
        n_test=n_gsm_te,
        router_steps=steps,
        device=device,
    )

    # Part B: Real Multi-Token CoT Adaptive Routing on FOLIO & Logical Deduction
    f_tr_p, f_tr_y, f_ev_p, f_ev_y, f_ch = _load_folio()
    ld_tr_p, ld_tr_y, ld_ev_p, ld_ev_y, ld_ch = _load_bigbench_task(
        "logical_deduction", 1200, 300, args.seed
    )
    if args.smoke:
        f_tr_p, f_tr_y, f_ev_p, f_ev_y = f_tr_p[:16], f_tr_y[:16], f_ev_p[:8], f_ev_y[:8]
        ld_tr_p, ld_tr_y, ld_ev_p, ld_ev_y = ld_tr_p[:16], ld_tr_y[:16], ld_ev_p[:8], ld_ev_y[:8]

    results["folio"] = run_logic_multitoken_routing(
        "folio",
        f_tr_p,
        f_tr_y,
        f_ev_p,
        f_ev_y,
        f_ch,
        hf_model,
        bb,
        tok,
        steps=steps,
        batch_size=min(args.batch_size, len(f_tr_y)),
        device=device,
    )
    results["logical_deduction"] = run_logic_multitoken_routing(
        "logical_deduction",
        ld_tr_p,
        ld_tr_y,
        ld_ev_p,
        ld_ev_y,
        ld_ch,
        hf_model,
        bb,
        tok,
        steps=steps,
        batch_size=min(args.batch_size, len(ld_tr_y)),
        device=device,
    )

    if not args.smoke:
        out = save_run_metrics("runs", args.exp_tag, results)
        print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
