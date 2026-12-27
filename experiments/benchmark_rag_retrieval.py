"""Real-World RETRIEVAL / RAG Benchmarks: HotpotQA Multi-Hop Retrieval & SQuAD v2 Abstention.

Tests our Layer-28 Multimodal Free-Energy EBM on TWO real retrieval / RAG workloads
on a 100% frozen LLM (Qwen/Qwen3-0.6B or Qwen/Qwen3-1.7B):

  1. Task R1 — HotpotQA Multi-Document Evidence Retrieval & Compositional 2-Hop RAG:
     - Each prompt presents a real multi-hop question + 4 Wikipedia passages [A, B, C, D]
       containing 2 GOLD supporting documents + 2 hard HotpotQA distractors.
     - Hop-1 Retrieval (Precision@1): identify a gold supporting document in 1 token.
     - Hop-2 Compositional Iterative Retrieval (KILLER RAG DEMO — ZERO document re-encoding!):
       After picking Hop-1 doc `d1`, compose:
           E_total(z) = E_retrieval(x_docs, z) + w * E_exclude("Exclude {d1}...", z)
       using an UNSEEN paraphrase of our Universal Open-Vocab Barrier in < 1 ms to retrieve
       the 2nd gold supporting hop document `d2` (Exact 2-Hop Support Retrieval % vs
       16.7% random and vs Greedy/B0-LoRA!).

  2. Task R2 — SQuAD v2 RAG Anti-Hallucination / Answerability Gate (50% answerable / 50%
     adversarially unanswerable):
     - Given a retrieved Wikipedia passage + question, decide Yes (answerable) vs No
       (insufficient evidence -> ABSTAIN / re-query retriever!).
     - Compares Greedy (K=0) vs B0-LoRA (T=1) vs L28-MM-EBM on Acc, CE, ECE, and AUROC!
"""

from __future__ import annotations

import argparse
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from audit_overfit_and_ood import _UNSEEN_PARAPHRASES, train_universal_semantic_barrier
from benchmark_b0_lora_vs_ebm import B0LoRACoda, _error_auroc, compute_ece
from benchmark_energy_composition import _CHOICES, _encode_prompt_list
from benchmark_l28_multimodal_composition import _compute_z0
from benchmark_semantic_ebm_composition import compose_semantic_ebm
from datasets import load_dataset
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


def _trim_words(text: str, max_words: int = 55) -> str:
    words = text.split()
    return " ".join(words[:max_words]) + ("..." if len(words) > max_words else "")


def _build_hotpot_dataset(
    split: str, num_samples: int, seed: int = 42
) -> tuple[list[str], list[set[int]]]:
    """Build 4-passage (2 gold supporting docs + 2 distractors) HotpotQA retrieval prompts."""
    rng = random.Random(seed)
    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split)
    indices = list(range(len(ds)))
    rng.shuffle(indices)

    prompts: list[str] = []
    gold_sets: list[set[int]] = []
    for idx in indices:
        if len(prompts) >= num_samples:
            break
        row = ds[idx]
        sf_titles = list(dict.fromkeys(row["supporting_facts"]["title"]))
        if len(sf_titles) != 2:
            continue
        ctx_titles = row["context"]["title"]
        ctx_sents = row["context"]["sentences"]
        title_to_txt = {
            t: _trim_words(" ".join(sents), max_words=55)
            for t, sents in zip(ctx_titles, ctx_sents, strict=True)
        }
        if not all(t in title_to_txt for t in sf_titles):
            continue
        distractors = [t for t in ctx_titles if t not in sf_titles]
        if len(distractors) < 2:
            continue
        picked = [(t, True) for t in sf_titles] + [
            (t, False) for t in rng.sample(distractors, 2)
        ]
        rng.shuffle(picked)
        docs_block = "\n".join(
            f"[{_CHOICES[i]}] {t}: {title_to_txt[t]}" for i, (t, _) in enumerate(picked)
        )
        prompts.append(
            f"Question: {row['question']}\n\nRetrieved Passages:\n{docs_block}\n\n"
            "Which passage contains essential supporting evidence to answer the question? "
            "Respond with only one letter (A, B, C, or D).\nAnswer:"
        )
        gold_sets.append({i for i, (_, is_g) in enumerate(picked) if is_g})
    return prompts, gold_sets


def _build_squad2_dataset(
    split: str, num_samples: int, seed: int = 42
) -> tuple[list[str], list[int]]:
    """Build 50/50 balanced SQuAD v2 RAG answerability prompts (1=Yes, 0=No/Unanswerable)."""
    rng = random.Random(seed)
    ds = load_dataset("rajpurkar/squad_v2", split=split)
    pos_rows, neg_rows = [], []
    for row in ds:
        if len(row["answers"]["text"]) > 0:
            pos_rows.append(row)
        else:
            neg_rows.append(row)
    rng.shuffle(pos_rows)
    rng.shuffle(neg_rows)
    half = num_samples // 2
    picked = [(r, 1) for r in pos_rows[:half]] + [(r, 0) for r in neg_rows[:half]]
    rng.shuffle(picked)

    prompts, labels = [], []
    for row, lbl in picked:
        passage = _trim_words(str(row["context"]), max_words=150)
        prompts.append(
            f"Passage: {passage}\nQuestion: {row['question']}\n"
            "Does the passage contain enough information to answer the question? "
            "Respond with only Yes or No.\nAnswer:"
        )
        labels.append(lbl)
    return prompts, labels


def _train_soft_multilabel_lora(
    model: B0LoRACoda,
    backbone: SplitBackbone,
    h_seq: torch.Tensor,
    mask: torch.Tensor,
    soft_targets: torch.Tensor,
    choice_t: torch.Tensor,
    *,
    device: torch.device,
    steps: int = 300,
    batch_size: int = 16,
) -> None:
    n = int(h_seq.shape[0])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        lg = model.forward_logits(
            backbone, h_seq[idx].to(device), attention_mask=mask[idx].to(device)
        ).float()[:, choice_t]
        tgt = soft_targets[idx].to(device)
        loss = -(tgt * F.log_softmax(lg, dim=-1)).sum(dim=-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()


def _train_soft_multilabel_l28_ebm(
    ebm: MultimodalPretrainedEBM,
    backbone: SplitBackbone,
    h_seq: torch.Tensor,
    mask: torch.Tensor,
    z0_all: torch.Tensor,
    soft_targets: torch.Tensor,
    choice_t: torch.Tensor,
    *,
    device: torch.device,
    steps: int = 300,
    batch_size: int = 16,
) -> None:
    """Train MultimodalPretrainedEBM on multi-label retrieval (2 gold docs -> 2 deep valleys!)."""
    n = int(h_seq.shape[0])
    ebm.train()
    opt = torch.optim.AdamW(ebm.parameter_groups(ctx_lr=2e-4, head_lr=5e-4, weight_decay=0.01))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    scale = ebm.h_rms_scale.to(device=device, dtype=torch.float32)
    m_cnt = ebm.num_modes
    t0 = time.perf_counter()

    for step_i in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        ctx_b = h_seq[idx].to(device)
        mask_b = mask[idx].to(device)
        z0_b = z0_all[idx].to(device)
        tgt = soft_targets[idx].to(device)  # (B, K_cls)

        mem = ebm.encode_context(backbone, ctx_b, ctx_mask=mask_b, anchor_h=z0_b)
        lg_bel = mem["belief_logits"][:, choice_t]
        loss_belief = -(tgt * F.log_softmax(lg_bel, dim=-1)).sum(dim=-1).mean()

        # Full-vocab focus regularizer so top-M valleys land on valid class tokens
        # (general KL toward full-vocab soft target over choice_t).
        full_log_p = F.log_softmax(mem["belief_logits"], dim=-1)[:, choice_t]
        loss_full = -(tgt * full_log_p).sum(dim=-1).mean()

        # Train all M continuous valleys to decode cleanly to their top_ids.
        lg_modes = decode_coda_hidden_fp32(backbone, mem["mus"] * scale)
        loss_valley = F.cross_entropy(
            lg_modes.reshape(batch_size * m_cnt, -1), mem["top_ids"].detach().reshape(-1)
        )
        loss_norm = mem["delta"].pow(2).mean()
        loss = 0.5 * loss_belief + 0.5 * loss_full + 0.5 * loss_valley + 0.02 * loss_norm

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ebm.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step_i + 1) % 100 == 0 or step_i + 1 == steps:
            print(
                f"  [RAG-EBM {step_i + 1:3d}/{steps} {time.perf_counter() - t0:4.1f}s] "
                f"belief={float(loss_full.detach()):.3f} valley={float(loss_valley.detach()):.3f}"
            )


def _eval_binary_rag(
    logits_2way: torch.Tensor, labels: list[int]
) -> dict[str, float]:
    tgt = torch.tensor(labels, dtype=torch.long)
    probs = F.softmax(logits_2way, dim=-1)
    cf, pr = probs.max(dim=-1)
    corrs = (pr == tgt).to(torch.int64).tolist()
    return {
        "acc": round(sum(corrs) / len(labels), 4),
        "ce": round(float(F.cross_entropy(logits_2way, tgt)), 4),
        "ece": round(compute_ece(cf.tolist(), corrs), 4),
        "error_auroc": round(_error_auroc(cf.tolist(), corrs, higher_means_error=False), 4),
        "answerable_auroc": round(
            _error_auroc(probs[:, 1].tolist(), labels, higher_means_error=False), 4
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HotpotQA Multi-Hop Retrieval & SQuAD v2 RAG")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train-samples", type=int, default=1500)
    parser.add_argument("--eval-samples", type=int, default=800)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="rag-retrieval-ebm-qwen06b")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    bb = SplitBackbone.from_config(
        BackboneConfig(name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True),
        device=device,
    )
    tok = AutoTokenizer.from_pretrained(args.backbone)
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in _CHOICES]
    choice_t = torch.tensor(choice_ids, device=device)
    yn_ids = [
        tok.encode("No", add_special_tokens=False)[0],
        tok.encode("Yes", add_special_tokens=False)[0],
    ]
    yn_t = torch.tensor(yn_ids, device=device)

    m_cfg = MethodConfig(
        name="ebm", steps=8, ebm_d_model=512, ebm_score_layers=2,
        ebm_dropout=0.1, ebm_step_size=0.35, ebm_epsilon=0.80,
    )
    all_res: dict[str, Any] = {"backbone": args.backbone}

    # =====================================================================
    # TASK R1: HotpotQA Multi-Hop Document Retrieval + Compositional 2-Hop
    # =====================================================================
    print(f"\n=== TASK R1: HotpotQA Multi-Hop Document Retrieval ({args.backbone}) ===")
    hp_tr_p, hp_tr_g = _build_hotpot_dataset("train", args.train_samples, seed=args.seed)
    hp_ev_p, hp_ev_g = _build_hotpot_dataset("validation", args.eval_samples, seed=args.seed + 1)
    tr_h, tr_m = _encode_prompt_list(bb, tok, hp_tr_p, max_len=440, device=device)
    ev_h, ev_m = _encode_prompt_list(bb, tok, hp_ev_p, max_len=440, device=device)
    tr_z0 = _compute_z0(bb, tr_h, tr_m, device)
    ev_z0 = _compute_z0(bb, ev_h, ev_m, device)
    tr_soft = torch.tensor([[0.5 if c in g else 0.0 for c in range(4)] for g in hp_tr_g])
    n_ev = len(hp_ev_g)

    def _eval_hop1_and_top2(lg4: torch.Tensor) -> dict[str, float]:
        top2 = lg4.topk(2, dim=-1).indices.tolist()
        p1 = sum(int(r[0] in hp_ev_g[i]) for i, r in enumerate(top2)) / n_ev
        both_logits = sum(int(set(r) == hp_ev_g[i]) for i, r in enumerate(top2)) / n_ev
        return {"hop1_prec1": round(p1, 4), "oracle_top2_exact_both_hops": round(both_logits, 4)}

    # Greedy baseline
    with torch.no_grad():
        lg_g = torch.cat([
            bb.run_coda(ev_h[s:s + 32].to(device), attention_mask=ev_m[s:s + 32].to(device),
                        last_token_only=True)[:, -1, :].float()[:, choice_t].cpu()
            for s in range(0, n_ev, 32)
        ])
    r_hp_greedy = _eval_hop1_and_top2(lg_g)

    # B0 LoRA baseline
    lora_hp = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
    _train_soft_multilabel_lora(
        lora_hp, bb, tr_h, tr_m, tr_soft, choice_t, device=device,
        steps=args.steps, batch_size=args.batch_size,
    )
    lora_hp.eval()
    with torch.no_grad():
        lg_l = torch.cat([
            lora_hp.forward_logits(
                bb, ev_h[s:s + 32].to(device), attention_mask=ev_m[s:s + 32].to(device)
            ).float()[:, choice_t].cpu()
            for s in range(0, n_ev, 32)
        ])
    r_hp_lora = _eval_hop1_and_top2(lg_l)

    # L28 Multimodal Retrieval EBM
    e_ret = MultimodalPretrainedEBM(
        bb, m_cfg, num_modes=6, valley_sep=12.0, num_ctx_layers=4, xattn_gamma=0.0,
        use_lora=True, lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    e_ret.set_latent_scale(tr_z0)
    _train_soft_multilabel_l28_ebm(
        e_ret, bb, tr_h, tr_m, tr_z0, tr_soft, choice_t, device=device,
        steps=args.steps, batch_size=args.batch_size,
    )
    e_ret.eval()

    # Universal Barrier trained ONLY on synthetic rules (ZERO HotpotQA data!)
    u_bar = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    u_bar.h_rms_scale.copy_(e_ret.h_rms_scale)
    train_universal_semantic_barrier(u_bar, bb, tok, device=device, steps=350, seed=args.seed)
    u_bar.eval()

    # Hop-1 via E_retrieval + Iterative Hop-2 via E_retrieval + w * E_exclude(Hop-1) (NO re-encode!)
    ret_mems: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
    lg_e_list, hop1_picks = [], []
    with torch.no_grad():
        for s in range(0, n_ev, 32):
            e = min(s + 32, n_ev)
            mb = ev_m[s:e].to(device)
            mem = e_ret.encode_context(
                bb, ev_h[s:e].to(device), ctx_mask=mb, anchor_h=ev_z0[s:e].to(device)
            )
            ret_mems.append((mem, mb))
            lg4 = mem["belief_logits"][:, choice_t]
            lg_e_list.append(lg4.cpu())
            zk1, _ = e_ret.refine_from_mem(
                mem, ev_z0[s:e].to(device), steps=1, step_size=0.35, ctx_mask=mb, multi_chain=True
            )
            lg1 = decode_coda_hidden_fp32(bb, zk1)[:, choice_t]
            hop1_picks.extend(lg1.argmax(-1).cpu().tolist())
    r_hp_ebm = _eval_hop1_and_top2(torch.cat(lg_e_list))

    # Compose Hop-2 exclusion prompts using UNSEEN paraphrases ("Exclude {d1}...")
    excl_prompts = [
        f"{_UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)].format(forb=_CHOICES[d1])}\nAnswer:"
        for i, d1 in enumerate(hop1_picks)
    ]
    ph, pm = _encode_prompt_list(bb, tok, excl_prompts, max_len=64, device=device)
    bar_mems = []
    with torch.no_grad():
        for s in range(0, n_ev, 32):
            e = min(s + 32, n_ev)
            me = u_bar.encode_context(bb, ph[s:e].to(device), ctx_mask=pm[s:e].to(device))
            bar_mems.append({"p_forb": me["p_forb"].to(dtype=torch.bfloat16).cpu()})

    t_hop2 = time.perf_counter()
    hop2_picks: list[int] = []
    with torch.no_grad():
        for bi, s in enumerate(range(0, n_ev, 32)):
            e = min(s + 32, n_ev)
            mem_s, m_s = ret_mems[bi]
            zk2 = compose_semantic_ebm(
                bb, e_ret, u_bar, mem_s, [bar_mems[bi]], m_s, ev_z0[s:e].to(device),
                w_pol=8.0, steps=1, step_size=0.35, eps_rel=1.0, multi_chain=True,
            )
            lg2 = decode_coda_hidden_fp32(bb, zk2)[:, choice_t]
            hop2_picks.extend(lg2.argmax(-1).cpu().tolist())
    hop2_ms = round((time.perf_counter() - t_hop2) * 1000.0, 1)

    ebm_h1 = sum(int(hop1_picks[i] in hp_ev_g[i]) for i in range(n_ev)) / n_ev
    ebm_distinct = sum(int(hop2_picks[i] != hop1_picks[i]) for i in range(n_ev)) / n_ev
    ebm_both = sum(int({hop1_picks[i], hop2_picks[i]} == hp_ev_g[i]) for i in range(n_ev)) / n_ev
    r_hp_comp = {
        "ebm_hop1_prec1": round(ebm_h1, 4),
        "hop2_distinct_compliance": round(ebm_distinct, 4),
        "compositional_exact_both_hops": round(ebm_both, 4),
        "hop2_compose_ms_total": hop2_ms,
    }
    print(f"  HotpotQA Greedy (K=0)   | {r_hp_greedy}")
    print(f"  HotpotQA B0-LoRA (T=1)  | {r_hp_lora}")
    print(f"  HotpotQA L28-MM-EBM     | {r_hp_ebm}")
    print(f"  HotpotQA 2-Hop Compose  | {r_hp_comp}  (random both-hops = 0.1667)")
    all_res["hotpotqa_retrieval"] = {
        "n_eval": n_ev,
        "greedy": r_hp_greedy,
        "b0_lora": r_hp_lora,
        "ebm_belief": r_hp_ebm,
        "ebm_compositional_2hop": r_hp_comp,
    }

    # =====================================================================
    # TASK R2: SQuAD v2 RAG Anti-Hallucination / Answerability Gate
    # =====================================================================
    print(f"\n=== TASK R2: SQuAD v2 RAG Anti-Hallucination Gate ({args.backbone}) ===")
    sq_tr_p, sq_tr_y = _build_squad2_dataset("train", args.train_samples, seed=args.seed)
    sq_ev_p, sq_ev_y = _build_squad2_dataset("validation", args.eval_samples, seed=args.seed + 1)
    str_h, str_m = _encode_prompt_list(bb, tok, sq_tr_p, max_len=320, device=device)
    sev_h, sev_m = _encode_prompt_list(bb, tok, sq_ev_p, max_len=320, device=device)
    str_z0 = _compute_z0(bb, str_h, str_m, device)
    sev_z0 = _compute_z0(bb, sev_h, sev_m, device)
    str_soft = F.one_hot(torch.tensor(sq_tr_y, dtype=torch.long), num_classes=2).float()
    n_sq = len(sq_ev_y)

    with torch.no_grad():
        lg_sq_g = torch.cat([
            bb.run_coda(sev_h[s:s + 32].to(device), attention_mask=sev_m[s:s + 32].to(device),
                        last_token_only=True)[:, -1, :].float()[:, yn_t].cpu()
            for s in range(0, n_sq, 32)
        ])
    r_sq_greedy = _eval_binary_rag(lg_sq_g, sq_ev_y)

    lora_sq = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
    _train_soft_multilabel_lora(
        lora_sq, bb, str_h, str_m, str_soft, yn_t, device=device,
        steps=args.steps, batch_size=args.batch_size,
    )
    lora_sq.eval()
    with torch.no_grad():
        lg_sq_l = torch.cat([
            lora_sq.forward_logits(
                bb, sev_h[s:s + 32].to(device), attention_mask=sev_m[s:s + 32].to(device)
            ).float()[:, yn_t].cpu()
            for s in range(0, n_sq, 32)
        ])
        lg_sq_l_tr = torch.cat([
            lora_sq.forward_logits(
                bb, str_h[s:s + 32].to(device), attention_mask=str_m[s:s + 32].to(device)
            ).float()[:, yn_t].cpu()
            for s in range(0, len(sq_tr_y), 32)
        ])
    r_sq_lora = _eval_binary_rag(lg_sq_l, sq_ev_y)
    r_sq_lora_tr = _eval_binary_rag(lg_sq_l_tr, sq_tr_y)

    e_sq = MultimodalPretrainedEBM(
        bb, m_cfg, num_modes=4, valley_sep=12.0, num_ctx_layers=4, xattn_gamma=0.0,
        use_lora=True, lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    e_sq.set_latent_scale(str_z0)
    _train_soft_multilabel_l28_ebm(
        e_sq, bb, str_h, str_m, str_z0, str_soft, yn_t, device=device,
        steps=args.steps, batch_size=args.batch_size,
    )
    e_sq.eval()
    with torch.no_grad():
        lg_sq_e = torch.cat([
            e_sq.encode_context(
                bb, sev_h[s:s + 32].to(device), ctx_mask=sev_m[s:s + 32].to(device),
                anchor_h=sev_z0[s:s + 32].to(device),
            )["belief_logits"][:, yn_t].cpu()
            for s in range(0, n_sq, 32)
        ])
        lg_sq_e_tr = torch.cat([
            e_sq.encode_context(
                bb, str_h[s:s + 32].to(device), ctx_mask=str_m[s:s + 32].to(device),
                anchor_h=str_z0[s:s + 32].to(device),
            )["belief_logits"][:, yn_t].cpu()
            for s in range(0, len(sq_tr_y), 32)
        ])
    r_sq_ebm = _eval_binary_rag(lg_sq_e, sq_ev_y)
    r_sq_ebm_tr = _eval_binary_rag(lg_sq_e_tr, sq_tr_y)

    print(f"  SQuAD v2 Greedy (K=0)   | val={r_sq_greedy}")
    print(f"  SQuAD v2 B0-LoRA (T=1)  | train_acc={r_sq_lora_tr['acc']} val={r_sq_lora}")
    print(f"  SQuAD v2 L28-MM-EBM     | train_acc={r_sq_ebm_tr['acc']} val={r_sq_ebm}")
    all_res["squad2_rag_gate"] = {
        "n_eval": n_sq,
        "greedy": r_sq_greedy,
        "b0_lora_train": r_sq_lora_tr,
        "b0_lora_val": r_sq_lora,
        "ebm_train": r_sq_ebm_tr,
        "ebm_val": r_sq_ebm,
    }

    out = save_run_metrics("runs", args.exp_tag, all_res)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
