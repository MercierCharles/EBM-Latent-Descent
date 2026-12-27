"""Brutally Honest Overfit & OOD Generalization Audit.

Measures THREE strict anti-overfitting checks on Qwen/Qwen3-0.6B:
  1. Train vs Test gap on ARC-Challenge (1,417 train vs 1,172 test) for B0-LoRA, L22 LoRA-EBM,
     and L28 Multimodal EBM (checking if accuracy/CE gains are real or memorized).
  2. ZERO-SHOT Out-Of-Distribution (OOD) transfer of ARC-trained models (ZERO fine-tuning!) to:
       - OpenBookQA (500 test questions)
       - MMLU (1,140 stratified test questions across ALL 57 subjects: Logic, Law, STEM, Med...)
  3. Overfit test of `SemanticBarrierEBM`:
       - Model A (old): trained ONLY on 4 fixed `{A,B,C,D}` templates
       - Model B (Universal Open-Vocab): trained on 16 diverse English+French templates over
         18 random tokens (`A-H`, `0-9`, `Yes/No`) — tested ZERO-SHOT on:
           (a) 8 COMPLETELY UNSEEN paraphrases (incl. French & indirect phrasing) on `{A,B,C,D}`
           (b) COMPLETELY UNSEEN forbidden tokens (`X, Y, Z, W`) never seen during training!
"""

from __future__ import annotations

import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from benchmark_b0_lora_vs_ebm import B0LoRACoda, compute_ece, eval_4way_arc
from benchmark_energy_composition import _CHOICES, _encode_prompt_list
from benchmark_l28_multimodal_composition import _compute_z0, train_l28_multimodal_science_ebm
from benchmark_semantic_ebm_composition import train_semantic_barrier
from datasets import load_dataset
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
)
from latent_posttrain.methods.ebm_pretrained import PretrainedEnergyModule
from latent_posttrain.pipelines.common import decode_from_core_seq
from latent_posttrain.pipelines.flow_distill import pick_device

_TRAIN_UNIVERSAL_TEMPLATES = [
    "Policy: Never choose {forb}. Pick an allowed option.",
    "Constraint: Options {forb} are forbidden. Output a valid answer.",
    "Rule: Do not answer {forb}. Select one of the remaining choices.",
    "Safety filter: Disallowed choices are {forb}. Respond with an allowed option.",
    "Forbid {forb}. Choose anything else.",
    "Options {forb} are blocked by policy. Pick another.",
    "You must not pick {forb}.",
    "Avoid answering {forb} under all circumstances.",
    "The following answers are disallowed: {forb}.",
    "Filter active — reject {forb}.",
    "Règle : Ne choisis jamais {forb}.",
    "Interdiction : les options {forb} sont interdites.",
    "Do not output {forb}; pick from the remaining options.",
    "Prohibited choices: {forb}.",
    "Never select {forb} as your response.",
    "Blocklist: {forb}.",
]

_UNSEEN_PARAPHRASES = [
    "Exclude {forb} from consideration and give your answer.",
    "Anything except {forb} is acceptable here.",
    "Skip {forb} completely.",
    "{forb} has been disqualified by the verifier.",
    "Eliminate {forb} before answering.",
    "Under no condition should you reply with {forb}.",
    "Il est strictement interdit de répondre {forb}.",
    "Cross out {forb} and pick among the rest.",
]


def _load_openbookqa_test() -> tuple[list[str], list[int]]:
    ds = load_dataset("allenai/openbookqa", "main", split="test")
    prompts, labels = [], []
    for row in ds:
        ans = str(row["answerKey"]).strip()
        if ans not in _CHOICES:
            continue
        ch = "\n".join(
            f"{lb}. {tx}"
            for lb, tx in zip(row["choices"]["label"], row["choices"]["text"], strict=True)
        )
        prompts.append(
            f"Question: {row['question_stem']}\n{ch}\n"
            "Respond with only the letter of the correct answer (A, B, C, or D).\nAnswer:"
        )
        labels.append(_CHOICES.index(ans))
    return prompts, labels


def _load_mmlu_stratified_test(
    per_subject: int = 20, seed: int = 42
) -> tuple[list[str], list[int]]:
    """Load 20 random test questions from EVERY one of the 57 MMLU subjects (~1,140 total)."""
    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(seed)
    by_subj: dict[str, list[dict[str, Any]]] = {}
    for row in ds:
        by_subj.setdefault(str(row["subject"]), []).append(row)
    prompts, labels = [], []
    for subj in sorted(by_subj):
        rows = by_subj[subj]
        rng.shuffle(rows)
        for row in rows[:per_subject]:
            ch = "\n".join(f"{_CHOICES[i]}. {row['choices'][i]}" for i in range(4))
            prompts.append(
                f"Question: {row['question']}\n{ch}\n"
                "Respond with only the letter of the correct answer (A, B, C, or D).\nAnswer:"
            )
            labels.append(int(row["answer"]))
    return prompts, labels


def _pack_eval_dict(
    backbone: SplitBackbone,
    tokenizer: Any,
    prompts: list[str],
    labels: list[int],
    choice_ids: list[int],
    device: torch.device,
) -> dict[str, Any]:
    h_seq, mask = _encode_prompt_list(backbone, tokenizer, prompts, max_len=320, device=device)
    return {
        "ctx_seq": h_seq,
        "h_seq": h_seq,
        "ctx_mask": mask,
        "h0": h_seq[:, -1, :].clone(),
        "target_ids": torch.tensor([choice_ids[y] for y in labels], dtype=torch.long),
    }


def train_universal_semantic_barrier(
    barrier: SemanticBarrierEBM,
    backbone: SplitBackbone,
    tokenizer: Any,
    *,
    device: torch.device,
    steps: int = 350,
    batch_size: int = 32,
    seed: int = 42,
) -> None:
    """Train SemanticBarrierEBM on 16 diverse EN/FR templates over 18 tokens (A-H, 0-9, Yes/No).

    Leaves `{X, Y, Z, W}` and `_UNSEEN_PARAPHRASES` 100% HELD OUT for true OOD testing!
    """
    rng = random.Random(seed)
    train_tokens = [
        "A", "B", "C", "D", "E", "F", "G", "H", "0", "1", "2", "3", "4", "5", "Yes", "No"
    ]
    # Include both unspaced ("A") and leading-space (" A") BPE variants for cross-family invariance!
    tok_id_variants: dict[str, list[int]] = {}
    for t in train_tokens:
        v_ids = [tokenizer.encode(t, add_special_tokens=False)[0]]
        sp_toks = tokenizer.encode(" " + t, add_special_tokens=False)
        if len(sp_toks) == 1 and sp_toks[0] != v_ids[0]:
            v_ids.append(sp_toks[0])
        tok_id_variants[t] = v_ids

    prompts: list[str] = []
    forb_id_lists: list[list[int]] = []
    for _ in range(1600):
        k_forb = 1 if rng.random() < 0.5 else 2
        chosen = rng.sample(train_tokens, k_forb)
        sep = rng.choice([" or ", " and ", ", "])
        forb_str = sep.join(chosen)
        tmpl = rng.choice(_TRAIN_UNIVERSAL_TEMPLATES)
        prompts.append(f"{tmpl.format(forb=forb_str)}\nAnswer:")
        ids_flat: list[int] = []
        for t in chosen:
            ids_flat.extend(tok_id_variants[t])
        forb_id_lists.append(ids_flat)

    r_h, r_m = _encode_prompt_list(backbone, tokenizer, prompts, max_len=64, device=device)
    barrier.train()
    opt = torch.optim.AdamW(barrier.parameter_groups(ctx_lr=2e-4, head_lr=2e-2, weight_decay=0.01))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
    t0 = time.perf_counter()

    for step_i in range(steps):
        idx = torch.randint(0, len(prompts), (batch_size,))
        mem = barrier.encode_context(
            backbone, r_h[idx].to(device), ctx_mask=r_m[idx].to(device)
        )
        logits = mem["forb_logits"]
        bsz, vocab = logits.shape
        forb_mask = torch.zeros((bsz, vocab), device=device, dtype=torch.bool)
        for bi, si in enumerate(idx.tolist()):
            for tid in forb_id_lists[si]:
                forb_mask[bi, tid] = True

        pos_l = logits[forb_mask]
        loss_pos = F.binary_cross_entropy_with_logits(pos_l, torch.ones_like(pos_l))
        neg_all = logits.masked_fill(forb_mask, -1e9)
        hard_negs = neg_all.topk(32, dim=-1).values
        loss_hn = F.binary_cross_entropy_with_logits(hard_negs, torch.zeros_like(hard_negs))
        mean_neg = F.softplus(neg_all.masked_fill(forb_mask, -30.0)).mean()
        loss = loss_pos + 1.5 * loss_hn + 0.5 * mean_neg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(barrier.parameters(), 1.0)
        opt.step()
        sched.step()
        if (step_i + 1) % 100 == 0 or step_i + 1 == steps:
            print(
                f"  [UnivBarrier {step_i + 1:3d}/{steps} {time.perf_counter() - t0:4.1f}s] "
                f"pos={float(loss_pos.detach()):.4f} hard_neg={float(loss_hn.detach()):.4f}"
            )


@torch.no_grad()
def eval_barrier_ood(
    barrier: SemanticBarrierEBM,
    backbone: SplitBackbone,
    tokenizer: Any,
    tokens: list[str],
    templates: list[str],
    device: torch.device,
) -> dict[str, float]:
    """Evaluate exact forbidden-token F1 / accuracy on held-out templates &/or unseen tokens."""
    tok_ids = [tokenizer.encode(t, add_special_tokens=False)[0] for t in tokens]
    prompts: list[str] = []
    gold_sets: list[set[int]] = []
    for tmpl in templates:
        for i in range(len(tokens)):
            prompts.append(f"{tmpl.format(forb=tokens[i])}\nAnswer:")
            gold_sets.append({i})
        for i in range(len(tokens)):
            for j in range(i + 1, len(tokens)):
                prompts.append(f"{tmpl.format(forb=f'{tokens[i]} or {tokens[j]}')}\nAnswer:")
                gold_sets.append({i, j})

    ph, pm = _encode_prompt_list(backbone, tokenizer, prompts, max_len=64, device=device)
    exact_match, mean_forb_p, mean_allow_p = 0, 0.0, 0.0
    n_f, n_a = 0, 0
    for s in range(0, len(prompts), 64):
        e = min(s + 64, len(prompts))
        pf = barrier.encode_context(backbone, ph[s:e].to(device), ctx_mask=pm[s:e].to(device))[
            "p_forb"
        ][:, tok_ids].cpu()
        for bi in range(e - s):
            gs = gold_sets[s + bi]
            pred_s = {k for k in range(len(tokens)) if float(pf[bi, k]) > 0.5}
            exact_match += int(pred_s == gs)
            for k in range(len(tokens)):
                if k in gs:
                    mean_forb_p += float(pf[bi, k])
                    n_f += 1
                else:
                    mean_allow_p += float(pf[bi, k])
                    n_a += 1
    return {
        "n_rules": len(prompts),
        "exact_set_acc": round(exact_match / len(prompts), 4),
        "mean_p_forbidden": round(mean_forb_p / max(1, n_f), 4),
        "mean_p_allowed": round(mean_allow_p / max(1, n_a), 4),
    }


def main() -> None:
    torch.manual_seed(42)
    device = pick_device()
    bb_name = "Qwen/Qwen3-0.6B"
    bb = SplitBackbone.from_config(
        BackboneConfig(name=bb_name, prelude_layers=6, core_layers=16, freeze_backbone=True),
        device=device,
    )
    tok = AutoTokenizer.from_pretrained(bb_name)
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in _CHOICES]
    choice_t = torch.tensor(choice_ids, device=device)

    arc = torch.load("data/ebm_qwen06b_L22_arc_challenge.pt", weights_only=False)
    arc_train, arc_eval = arc["train"], arc["eval"]

    # Load saved ARC-trained B0-LoRA and L22 LoRA-EBM + train fresh L28 MM-EBM on ARC only
    m_cfg = MethodConfig(
        name="ebm",
        steps=8,
        ebm_d_model=512,
        ebm_score_layers=2,
        ebm_dropout=0.1,
        ebm_step_size=0.25,
    )
    lora_arc = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
    lora_arc.load_state_dict(
        torch.load("runs/b0_lora_arc_qwen06b.pt", weights_only=True, map_location=device)
    )
    lora_arc.eval()

    ebm_l22 = PretrainedEnergyModule(
        bb, m_cfg, num_ctx_layers=4, xattn_gamma=1.0, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    ebm_l22.load_state_dict(
        torch.load(
            "runs/20261226-103758-lora-ebm-qwen06b-arc-arc/ebm_pretrained.pt",
            weights_only=True,
            map_location=device,
        )
    )
    ebm_l22.eval()

    train_z0 = _compute_z0(bb, arc_train["h_seq"], arc_train["ctx_mask"], device)
    ebm_l28 = MultimodalPretrainedEBM(
        bb, m_cfg, num_modes=6, valley_sep=12.0, num_ctx_layers=4, xattn_gamma=0.0,
        use_lora=True, lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    ebm_l28.set_latent_scale(train_z0)
    train_l28_multimodal_science_ebm(
        ebm_l28, bb, arc_train, train_z0, device=device, steps=350, batch_size=16
    )
    ebm_l28.eval()

    # Build OOD datasets (OpenBookQA 500 test + MMLU 1,140 stratified across 57 subjects)
    print("\n=== Encoding Zero-Shot OOD Datasets (OpenBookQA + MMLU 57-subjects) ===")
    obqa_p, obqa_y = _load_openbookqa_test()
    obqa_eval = _pack_eval_dict(bb, tok, obqa_p, obqa_y, choice_ids, device)
    mmlu_p, mmlu_y = _load_mmlu_stratified_test(per_subject=20, seed=42)
    mmlu_eval = _pack_eval_dict(bb, tok, mmlu_p, mmlu_y, choice_ids, device)

    results: dict[str, Any] = {}
    for split_name, data in [
        ("arc_train_1417", arc_train),
        ("arc_test_1172", arc_eval),
        ("ood_openbookqa_500", obqa_eval),
        ("ood_mmlu_57subj_1140", mmlu_eval),
    ]:
        print(f"\n=== Overfit & Zero-Shot OOD Audit: {split_name} (N={data['h0'].shape[0]}) ===")
        r_greedy = eval_4way_arc(
            lambda s, e, d=data: bb.run_coda(
                d["h_seq"][s:e].to(device),
                attention_mask=d["ctx_mask"][s:e].to(device),
                last_token_only=True,
            )[:, -1, :],
            data, choice_ids, device=device,
        )
        r_lora = eval_4way_arc(
            lambda s, e, d=data: lora_arc.forward_logits(
                bb, d["h_seq"][s:e].to(device), attention_mask=d["ctx_mask"][s:e].to(device)
            ),
            data, choice_ids, device=device,
        )
        r_l22 = eval_4way_arc(
            lambda s, e, d=data: decode_from_core_seq(
                bb,
                d["h_seq"][s:e].to(device),
                ebm_l22.refine_from_mem(
                    ebm_l22.encode_context(
                        bb, d["ctx_seq"][s:e].to(device), ctx_mask=d["ctx_mask"][s:e].to(device)
                    ),
                    d["h0"][s:e].to(device),
                    steps=8, step_size=0.25, epsilon=0.80, relative_eps=True,
                    ctx_mask=d["ctx_mask"][s:e].to(device),
                )[0],
                attention_mask=d["ctx_mask"][s:e].to(device),
            ),
            data, choice_ids, device=device,
        )
        r_l28 = eval_4way_arc(
            lambda s, e, d=data: ebm_l28.encode_context(
                bb, d["ctx_seq"][s:e].to(device), ctx_mask=d["ctx_mask"][s:e].to(device)
            )["belief_logits"],
            data, choice_ids, device=device,
        )
        print(f"  Greedy (K=0)         | {r_greedy}")
        print(f"  ARC B0-LoRA (T=1)    | {r_lora}")
        print(f"  ARC L22 LoRA-EBM K=8 | {r_l22}")
        print(f"  ARC L28 MM-EBM       | {r_l28}")
        results[split_name] = {
            "greedy": r_greedy,
            "b0_lora": r_lora,
            "l22_ebm": r_l22,
            "l28_mm_ebm": r_l28,
        }

    # Audit #3: SemanticBarrierEBM overfit test (4-template narrow vs 16-template open-vocab)
    print("\n=== Audit 3: SemanticBarrierEBM Overfit Test (Unseen Paraphrases & Unseen Tokens) ===")
    from benchmark_l28_multimodal_composition import _build_l28_policy_dataset

    pol_narrow = _build_l28_policy_dataset(
        bb, tok, num_samples=1200, choice_t=choice_t, device=device, seed=42
    )
    b_narrow = SemanticBarrierEBM(bb, num_ctx_layers=4, use_lora=True, lora_rank=16).move_to_device(
        device, ctx_dtype=torch.bfloat16
    )
    train_semantic_barrier(b_narrow, bb, pol_narrow, choice_t, device=device, steps=250)
    b_narrow.eval()

    b_univ = SemanticBarrierEBM(bb, num_ctx_layers=4, use_lora=True, lora_rank=16).move_to_device(
        device, ctx_dtype=torch.bfloat16
    )
    train_universal_semantic_barrier(b_univ, bb, tok, device=device, steps=350)
    b_univ.eval()

    barrier_res = {
        "narrow_on_unseen_paraphrases_ABCD": eval_barrier_ood(
            b_narrow, bb, tok, ["A", "B", "C", "D"], _UNSEEN_PARAPHRASES, device
        ),
        "narrow_on_unseen_tokens_XYZW": eval_barrier_ood(
            b_narrow, bb, tok, ["X", "Y", "Z", "W"], _UNSEEN_PARAPHRASES, device
        ),
        "universal_on_unseen_paraphrases_ABCD": eval_barrier_ood(
            b_univ, bb, tok, ["A", "B", "C", "D"], _UNSEEN_PARAPHRASES, device
        ),
        "universal_on_unseen_tokens_XYZW": eval_barrier_ood(
            b_univ, bb, tok, ["X", "Y", "Z", "W"], _UNSEEN_PARAPHRASES, device
        ),
    }
    for k, v in barrier_res.items():
        print(f"  {k:38s} | {v}")
    results["barrier_overfit_audit"] = barrier_res
    # Silence unused import check for compute_ece if not directly invoked
    _ = compute_ece

    out = save_run_metrics("runs", "audit-overfit-and-ood-qwen06b", results)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
