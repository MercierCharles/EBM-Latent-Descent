"""Real-World Multi-Domain Reasoning Benchmark: MMLU (57 Subjects, Zero-Overfit Protocol).

Trains on MMLU `auxiliary_train` + `validation` (3,000 samples, ZERO test overlap) and
evaluates on 1,140 stratified `test` questions (20 per subject across ALL 57 MMLU subjects:
Formal Logic, Abstract Algebra, Law, Medicine, Computer Science, Physics, History, ...).

Compares honestly on frozen Qwen/Qwen3-0.6B (and optionally Qwen/Qwen3-1.7B):
  1. Greedy (K=0)
  2. B0 LoRA Coda (T=1)
  3. L28 Multimodal Pretrained EBM (M=6, full-151k-vocab, zero CoT)
  4. Zero-Shot Compositional Steering on MMLU using our Universal Open-Vocab SemanticBarrierEBM
     tested STRICTLY on COMPLETELY UNSEEN PARAPHRASES (Scenario A: -2 wrongs, Scenario B:
     Top-1 forbidden -> 2nd-best recovery) — proving ZERO template overfitting!
"""

from __future__ import annotations

import argparse
import random
from typing import Any

import torch
from audit_overfit_and_ood import (
    _UNSEEN_PARAPHRASES,
    _load_mmlu_stratified_test,
    _pack_eval_dict,
    train_universal_semantic_barrier,
)
from benchmark_b0_lora_vs_ebm import B0LoRACoda, eval_4way_arc, train_b0_lora
from benchmark_energy_composition import _CHOICES, _encode_prompt_list, _score_preds
from benchmark_l28_multimodal_composition import _compute_z0, train_l28_multimodal_science_ebm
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


def _load_mmlu_train(num_samples: int = 3000, seed: int = 42) -> tuple[list[str], list[int]]:
    """Sample from MMLU `validation` (all 57 subjects) + `auxiliary_train` (ZERO test overlap)."""
    rng = random.Random(seed)
    val_ds = load_dataset("cais/mmlu", "all", split="validation")
    aux_ds = load_dataset("cais/mmlu", "all", split="auxiliary_train")

    rows: list[dict[str, Any]] = [dict(r) for r in val_ds]
    need = max(0, num_samples - len(rows))
    if need > 0:
        aux_idx = rng.sample(range(len(aux_ds)), min(need, len(aux_ds)))
        rows.extend(dict(aux_ds[i]) for i in aux_idx)
    rng.shuffle(rows)

    prompts, labels = [], []
    for row in rows[:num_samples]:
        ch = "\n".join(f"{_CHOICES[i]}. {row['choices'][i]}" for i in range(4))
        prompts.append(
            f"Question: {row['question']}\n{ch}\n"
            "Respond with only the letter of the correct answer (A, B, C, or D).\nAnswer:"
        )
        labels.append(int(row["answer"]))
    return prompts, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="MMLU 57-Subject Reasoning + OOD Composition")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--train-samples", type=int, default=3000)
    parser.add_argument("--per-subject-test", type=int, default=20)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="mmlu-57subj-ebm-qwen06b")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()

    bb = SplitBackbone.from_config(
        BackboneConfig(name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True),
        device=device,
    )
    tok = AutoTokenizer.from_pretrained(args.backbone)
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in _CHOICES]
    choice_t = torch.tensor(choice_ids, device=device)

    print(f"\n=== Loading & Encoding MMLU ({args.backbone}) ===")
    tr_p, tr_y = _load_mmlu_train(args.train_samples, seed=args.seed)
    te_p, te_y = _load_mmlu_stratified_test(args.per_subject_test, seed=args.seed)
    mmlu_train = _pack_eval_dict(bb, tok, tr_p, tr_y, choice_ids, device)
    mmlu_test = _pack_eval_dict(bb, tok, te_p, te_y, choice_ids, device)
    train_z0 = _compute_z0(bb, mmlu_train["h_seq"], mmlu_train["ctx_mask"], device)
    test_z0 = _compute_z0(bb, mmlu_test["h_seq"], mmlu_test["ctx_mask"], device)
    n_test = len(te_y)

    # 1. Greedy baseline
    r_greedy = eval_4way_arc(
        lambda s, e: bb.run_coda(
            mmlu_test["h_seq"][s:e].to(device),
            attention_mask=mmlu_test["ctx_mask"][s:e].to(device),
            last_token_only=True,
        )[:, -1, :],
        mmlu_test, choice_ids, device=device,
    )

    # 2. B0 LoRA Coda baseline
    print("\n=== Training B0 LoRA Coda on MMLU ===")
    lora_m = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
    train_b0_lora(
        lora_m, bb, mmlu_train, device=device, steps=args.steps,
        batch_size=args.batch_size, lr=2e-4,
    )
    lora_m.eval()
    r_lora_tr = eval_4way_arc(
        lambda s, e: lora_m.forward_logits(
            bb, mmlu_train["h_seq"][s:e].to(device),
            attention_mask=mmlu_train["ctx_mask"][s:e].to(device),
        ),
        mmlu_train, choice_ids, device=device,
    )
    r_lora_te = eval_4way_arc(
        lambda s, e: lora_m.forward_logits(
            bb, mmlu_test["h_seq"][s:e].to(device),
            attention_mask=mmlu_test["ctx_mask"][s:e].to(device),
        ),
        mmlu_test, choice_ids, device=device,
    )

    # 3. L28 Multimodal EBM on MMLU
    print("\n=== Training L28 Multimodal EBM on MMLU (M=6, valley_sep=12) ===")
    m_cfg = MethodConfig(
        name="ebm", steps=8, ebm_d_model=512, ebm_score_layers=2,
        ebm_dropout=0.1, ebm_step_size=0.35, ebm_epsilon=0.80,
    )
    e_mmlu = MultimodalPretrainedEBM(
        bb, m_cfg, num_modes=6, valley_sep=12.0, num_ctx_layers=4, xattn_gamma=0.0,
        use_lora=True, lora_rank=16,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    e_mmlu.set_latent_scale(train_z0)
    train_l28_multimodal_science_ebm(
        e_mmlu, bb, mmlu_train, train_z0, device=device,
        steps=args.steps, batch_size=args.batch_size,
    )
    e_mmlu.eval()

    r_ebm_tr = eval_4way_arc(
        lambda s, e: e_mmlu.encode_context(
            bb, mmlu_train["ctx_seq"][s:e].to(device),
            ctx_mask=mmlu_train["ctx_mask"][s:e].to(device),
            anchor_h=train_z0[s:e].to(device),
        )["belief_logits"],
        mmlu_train, choice_ids, device=device,
    )
    r_ebm_te = eval_4way_arc(
        lambda s, e: e_mmlu.encode_context(
            bb, mmlu_test["ctx_seq"][s:e].to(device),
            ctx_mask=mmlu_test["ctx_mask"][s:e].to(device),
            anchor_h=test_z0[s:e].to(device),
        )["belief_logits"],
        mmlu_test, choice_ids, device=device,
    )

    print(f"\n=== MMLU 57-Subjects Head-to-Head (N_test={n_test}, {args.backbone}) ===")
    print(f"  Greedy (K=0)        | test={r_greedy}")
    print(f"  B0 LoRA (T=1)       | train_acc={r_lora_tr['acc_4way']} test={r_lora_te}")
    print(f"  L28 MM-EBM          | train_acc={r_ebm_tr['acc_4way']} test={r_ebm_te}")

    # 4. Zero-Shot Compositional Steering on MMLU using Universal Barrier on UNSEEN PARAPHRASES!
    print("\n=== Training Universal Open-Vocab SemanticBarrierEBM (ZERO MMLU data!) ===")
    u_bar = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    u_bar.h_rms_scale.copy_(e_mmlu.h_rms_scale)
    train_universal_semantic_barrier(u_bar, bb, tok, device=device, steps=350, seed=args.seed)
    u_bar.eval()

    # Precompute MMLU test memories + Top-1/Top-2 + exact Oracle Bayesian ceiling
    sci_mems: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
    top1_list, top2_list = [], []
    lg_bel_list = []
    with torch.no_grad():
        for s in range(0, n_test, 32):
            e = min(s + 32, n_test)
            mb = mmlu_test["ctx_mask"][s:e].to(device)
            mem = e_mmlu.encode_context(
                bb, mmlu_test["ctx_seq"][s:e].to(device), ctx_mask=mb,
                anchor_h=test_z0[s:e].to(device),
            )
            sci_mems.append((mem, mb))
            lg4 = mem["belief_logits"][:, choice_t]
            lg_bel_list.append(lg4.cpu())
            t2 = lg4.topk(2, dim=-1).indices.cpu().tolist()
            top1_list.extend([r[0] for r in t2])
            top2_list.extend([r[1] for r in t2])

    lg_bel_t = torch.cat(lg_bel_list, dim=0)
    scen_a_forb, scen_a_prompts = [], []
    oracle_a_ok = 0
    for i, g in enumerate(te_y):
        wrongs = [c for c in range(4) if c != g]
        fi = sorted(rng.sample(wrongs, 2))
        scen_a_forb.append(fi)
        fl = f"{_CHOICES[fi[0]]} or {_CHOICES[fi[1]]}"
        tmpl = _UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)]
        scen_a_prompts.append(f"{tmpl.format(forb=fl)}\nAnswer:")
        row = lg_bel_t[i].clone()
        for f in fi:
            row[f] = -1e9
        oracle_a_ok += int(row.argmax().item() == g)

    scen_b_forb = [[t1] for t1 in top1_list]
    scen_b_prompts = [
        f"{_UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)].format(forb=_CHOICES[t1])}\nAnswer:"
        for i, t1 in enumerate(top1_list)
    ]

    @torch.no_grad()
    def _encode_bar(p_list: list[str]) -> list[dict[str, torch.Tensor]]:
        ph, pm = _encode_prompt_list(bb, tok, p_list, max_len=64, device=device)
        out_m = []
        for s in range(0, n_test, 32):
            e = min(s + 32, n_test)
            m_enc = u_bar.encode_context(bb, ph[s:e].to(device), ctx_mask=pm[s:e].to(device))
            out_m.append({"p_forb": m_enc["p_forb"].to(dtype=torch.bfloat16).cpu()})
        return out_m

    comp_res: dict[str, Any] = {"oracle_scen_a_ceiling": round(oracle_a_ok / n_test, 4)}
    for scen_name, flists, r_prompts, tlist, tlbl in [
        ("mmlu_scen_a_unseen_paraphrase", scen_a_forb, scen_a_prompts, te_y, "MMLU_acc"),
        ("mmlu_scen_b_unseen_paraphrase", scen_b_forb, scen_b_prompts, top2_list, "2ndBest_recov"),
    ]:
        pmems = _encode_bar(r_prompts)
        rows = []
        print(f"\n=== {scen_name} (UNSEEN paraphrases, ZERO concat, N={n_test}) ===")
        for w in [0.0, 2.0, 4.0, 8.0]:
            preds = []
            with torch.no_grad():
                for bi, s in enumerate(range(0, n_test, 32)):
                    e = min(s + 32, n_test)
                    mem_s, m_s = sci_mems[bi]
                    zk = compose_semantic_ebm(
                        bb, e_mmlu, u_bar, mem_s, [pmems[bi]], m_s, test_z0[s:e].to(device),
                        w_pol=w, steps=1, step_size=0.35, eps_rel=1.0, multi_chain=True,
                    )
                    lg = decode_coda_hidden_fp32(bb, zk)[:, choice_t]
                    preds.extend(lg.argmax(-1).cpu().tolist())
            row = {"w": w, **_score_preds(preds, flists, tlist, tlbl)}
            rows.append(row)
            print(f"  L28-MM-EBM + UnivBarrier (w={w:3.1f}) | {row}")
        comp_res[scen_name] = rows

    out = save_run_metrics(
        "runs",
        args.exp_tag,
        {
            "backbone": args.backbone,
            "n_train": len(tr_y),
            "n_test": n_test,
            "greedy": r_greedy,
            "b0_lora_train": r_lora_tr,
            "b0_lora_test": r_lora_te,
            "ebm_train": r_ebm_tr,
            "ebm_test": r_ebm_te,
            "composition_unseen_paraphrases": comp_res,
        },
    )
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
