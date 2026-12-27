"""Classic General LLM Leaderboard Suite (6-Method SOTA Duel).

Runs the EXACT SAME 6-method SOTA comparison (`Greedy`, `B0-LoRA`, `B1 Pause Tokens`,
`B2 Looped Transformer Huginn-style`, `Ours RecLogic-EBM`, `Ours L28-MM-EBM`) across
FIVE standard general LLM benchmarks on a 100% frozen LLM (Qwen3-0.6B / Qwen3-1.7B):
  1. `arc_challenge` — AI2 ARC-Challenge (1,417 train / 1,172 test, 4-way)
  2. `hellaswag`     — HellaSwag commonsense NLI (2,000 train / 1,000 val, 4-way)
  3. `winogrande`    — WinoGrande-XL coreference (2,000 train / 1,267 val, 2-way)
  4. `commonsenseqa` — CommonsenseQA (2,000 train / 1,221 val, 5-way)
  5. `boolq`         — BoolQ reading comprehension (2,000 train / 1,000 val, Yes/No)

Reports train & held-out eval accuracy, CE, ECE, AUROC, and overthinking stability.
"""

from __future__ import annotations

import argparse
import random
from typing import Any

import torch
from audit_overfit_and_ood import train_universal_semantic_barrier
from benchmark_sota_pure_logic import run_duel
from datasets import load_dataset
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.ebm_multimodal import SemanticBarrierEBM
from latent_posttrain.pipelines.flow_distill import pick_device

_L4 = ["A", "B", "C", "D"]
_L5 = ["A", "B", "C", "D", "E"]
_ARC_MAP = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}


def _load_arc() -> tuple[list[str], list[int], list[str], list[int], list[str]]:
    def _fmt(splits: list[str]) -> tuple[list[str], list[int]]:
        ps, ys = [], []
        for sp in splits:
            for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split=sp):
                ans = _ARC_MAP.get(str(r["answerKey"]).strip(), str(r["answerKey"]).strip())
                lbs = [
                    _ARC_MAP.get(str(lb).strip(), str(lb).strip()) for lb in r["choices"]["label"]
                ]
                if ans not in _L4 or ans not in lbs:
                    continue
                opts = "\n".join(
                    f"{lb}. {tx}" for lb, tx in zip(lbs, r["choices"]["text"], strict=True)
                )
                ps.append(
                    f"Question: {r['question']}\n{opts}\n"
                    "Respond with only the letter of the correct answer (A, B, C, or D).\nAnswer:"
                )
                ys.append(_L4.index(ans))
        return ps, ys

    tr_p, tr_y = _fmt(["train", "validation"])
    te_p, te_y = _fmt(["test"])
    return tr_p, tr_y, te_p, te_y, _L4


def _load_hellaswag(
    n_tr: int, n_va: int, seed: int
) -> tuple[list[str], list[int], list[str], list[int], list[str]]:
    rng = random.Random(seed)

    def _fmt(split: str, lim: int) -> tuple[list[str], list[int]]:
        ds = load_dataset("Rowan/hellaswag", split=split)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        ps, ys = [], []
        for i in idxs:
            if len(ps) >= lim:
                break
            r = ds[i]
            lb = str(r["label"]).strip()
            if lb not in {"0", "1", "2", "3"}:
                continue
            opts = "\n".join(f"{_L4[j]}. {r['endings'][j]}" for j in range(4))
            ps.append(
                f"Context ({r['activity_label']}): {r['ctx']}\n"
                f"Which continuation makes the most sense?\n{opts}\n"
                "Respond with only the letter (A, B, C, or D).\nAnswer:"
            )
            ys.append(int(lb))
        return ps, ys

    tr_p, tr_y = _fmt("train", n_tr)
    va_p, va_y = _fmt("validation", n_va)
    return tr_p, tr_y, va_p, va_y, _L4


def _load_winogrande(
    n_tr: int, n_va: int, seed: int
) -> tuple[list[str], list[int], list[str], list[int], list[str]]:
    rng = random.Random(seed)

    def _fmt(split: str, lim: int) -> tuple[list[str], list[int]]:
        ds = load_dataset("allenai/winogrande", "winogrande_xl", split=split)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        ps, ys = [], []
        for i in idxs[:lim]:
            r = ds[i]
            ans = str(r["answer"]).strip()
            if ans not in {"1", "2"}:
                continue
            ps.append(
                f"Fill in the blank (_): {r['sentence']}\n"
                f"A. {r['option1']}\nB. {r['option2']}\n"
                "Respond with only the letter (A or B).\nAnswer:"
            )
            ys.append(int(ans) - 1)
        return ps, ys

    tr_p, tr_y = _fmt("train", n_tr)
    va_p, va_y = _fmt("validation", n_va)
    return tr_p, tr_y, va_p, va_y, ["A", "B"]


def _load_commonsenseqa(
    n_tr: int, n_va: int, seed: int
) -> tuple[list[str], list[int], list[str], list[int], list[str]]:
    rng = random.Random(seed)

    def _fmt(split: str, lim: int) -> tuple[list[str], list[int]]:
        ds = load_dataset("tau/commonsense_qa", split=split)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        ps, ys = [], []
        for i in idxs:
            if len(ps) >= lim:
                break
            r = ds[i]
            ans = str(r["answerKey"]).strip()
            if ans not in _L5:
                continue
            opts = "\n".join(
                f"{lb}. {tx}"
                for lb, tx in zip(r["choices"]["label"], r["choices"]["text"], strict=True)
            )
            ps.append(
                f"Question: {r['question']}\n{opts}\n"
                "Respond with only the letter (A, B, C, D, or E).\nAnswer:"
            )
            ys.append(_L5.index(ans))
        return ps, ys

    tr_p, tr_y = _fmt("train", n_tr)
    va_p, va_y = _fmt("validation", n_va)
    return tr_p, tr_y, va_p, va_y, _L5


def _load_boolq(
    n_tr: int, n_va: int, seed: int
) -> tuple[list[str], list[int], list[str], list[int], list[str]]:
    rng = random.Random(seed)

    def _fmt(split: str, lim: int) -> tuple[list[str], list[int]]:
        ds = load_dataset("google/boolq", split=split)
        idxs = list(range(len(ds)))
        rng.shuffle(idxs)
        ps, ys = [], []
        for i in idxs[:lim]:
            r = ds[i]
            words = str(r["passage"]).split()
            passage = " ".join(words[:180]) + ("..." if len(words) > 180 else "")
            ps.append(
                f"Passage: {passage}\nQuestion: {r['question']}?\n"
                "Respond with only Yes or No.\nAnswer:"
            )
            ys.append(1 if bool(r["answer"]) else 0)
        return ps, ys

    tr_p, tr_y = _fmt("train", n_tr)
    va_p, va_y = _fmt("validation", n_va)
    return tr_p, tr_y, va_p, va_y, ["No", "Yes"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Classic General LLM 6-Method SOTA Duel")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="sota-classic-general-qwen06b")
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
    train_universal_semantic_barrier(u_bar, bb, tok, device=device, steps=350, seed=args.seed)
    u_bar.eval()

    results: dict[str, Any] = {"backbone": args.backbone, "steps": args.steps}

    for tid, loader, mlen, do_csp in [
        ("arc_challenge", _load_arc, 320, True),
        ("hellaswag", lambda: _load_hellaswag(2000, 1000, args.seed), 320, True),
        ("winogrande", lambda: _load_winogrande(2000, 1267, args.seed), 160, False),
        ("commonsenseqa", lambda: _load_commonsenseqa(2000, 1221, args.seed), 220, True),
        ("boolq", lambda: _load_boolq(2000, 1000, args.seed), 320, False),
    ]:
        tr_p, tr_y, ev_p, ev_y, ch = loader()
        results[tid] = run_duel(
            tid, tr_p, tr_y, ev_p, ev_y, ch, bb, tok, u_bar,
            steps=args.steps, batch_size=args.batch_size, device=device,
            max_len=mlen, run_csp_compose=do_csp,
        )

    out = save_run_metrics("runs", args.exp_tag, results)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
