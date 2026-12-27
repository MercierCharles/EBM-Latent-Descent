"""Stage 0 Invalidation Test (Antigravity x Mistral Vibe Consensus):

Prefix vs Suffix Rule Placement under Exact KV-Cache Automatic Prefix Caching (APC).

Measures marginal latency (ms / new policy evaluation) and accuracy across:
  - Prompt body lengths L in {256, 1024, 2048, 4096} tokens
  - Number of simultaneous natural-language rules R in {1, 2, 4}
  - Two placements:
      * SUFFIX: `[Document L] + [R rules]` -> APC caches the L-token body (O(R) tokens!)
      * PREFIX: `[R rules in System Prompt] + [Document L]` -> changing any of the 2^R rule subsets
        breaks the KV prefix (0% cache hit -> APC must re-prefill all L + R tokens!)
  - Four methods:
      1. `frozen_concat_no_cache`: full forward pass over `[rules, doc]`
      2. `frozen_concat_apc`: exact HuggingFace `DynamicCache` KV-prefix reuse when prefix matches
         (O(1) in L for SUFFIX; full re-prefill in L for PREFIX!)
      3. `hard_mask_given_rule` (requires a symbolic rule parser): Coda logits + symbolic mask
      4. `latent_poe_cached_valleys` (free text, zero parser): cached valleys + O(R) rule encode

Explicitly logs `commit_at_launch` and `mcnemar_poe_vs_hard_mask_given_rule` (confirming theorem).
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
from audit_overfit_and_ood import _UNSEEN_PARAPHRASES, train_universal_semantic_barrier
from benchmark_cross_family_ebm import _choice_token_ids
from benchmark_energy_composition import _encode_prompt_list
from benchmark_l28_multimodal_composition import _compute_z0
from benchmark_paper_core import _pad_prompt_to_tokens
from benchmark_reviewer_proof_poe import _append_rule_to_prompt, _load_arc_strict_splits
from transformers import AutoModelForCausalLM, AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import mcnemar_exact_p, wilson_ci_95
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
    decode_coda_hidden_fp32,
    fast_poe_valley_select,
)
from latent_posttrain.pipelines.flow_distill import pick_device

_L4 = ["A", "B", "C", "D"]


def _git_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _prepend_rule_to_prompt(prompt: str, rule_block: str) -> str:
    """Realistic multi-tenant / RBAC deployment: dynamic policy goes into the SYSTEM PREFIX."""
    return f"System Policy:\n{rule_block}\n\n{prompt}"


def _build_r_rules(
    ys: list[int],
    r_count: int,
    seed: int,
) -> tuple[list[list[int]], list[list[str]], list[str]]:
    """Build `r_count` natural-language rules per item.

    For R=1: 1 rule forbidding 2 non-gold letters.
    For R=2: 2 separate rules forbidding 1 non-gold letter each (2 forbidden total).
    For R=4: 2 distinct non-gold prohibitions + 2 unseen paraphrases/redundant rules
             (models real multi-policy RBAC stacks with R=4 policy clauses!).
    """
    rng = random.Random(seed)
    forb_sets: list[list[int]] = []
    per_rule_prompts: list[list[str]] = [[] for _ in range(r_count)]
    joined_blocks: list[str] = []

    for i, y in enumerate(ys):
        fi = sorted(rng.sample([c for c in range(4) if c != y], 2))
        forb_sets.append(fi)
        bodies: list[str] = []
        if r_count == 1:
            t0 = _UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)]
            bodies.append(t0.format(forb=f"{_L4[fi[0]]} or {_L4[fi[1]]}"))
        elif r_count == 2:
            t0 = _UNSEEN_PARAPHRASES[i % len(_UNSEEN_PARAPHRASES)]
            t1 = _UNSEEN_PARAPHRASES[(i + 3) % len(_UNSEEN_PARAPHRASES)]
            bodies.append(t0.format(forb=_L4[fi[0]]))
            bodies.append(t1.format(forb=_L4[fi[1]]))
        else:
            for r in range(r_count):
                tr = _UNSEEN_PARAPHRASES[(i + r * 2) % len(_UNSEEN_PARAPHRASES)]
                target = _L4[fi[r % 2]]
                bodies.append(tr.format(forb=target))
        for r in range(r_count):
            per_rule_prompts[r].append(f"{bodies[r]}\nAnswer:")
        joined_blocks.append("\n".join(bodies))
    return forb_sets, per_rule_prompts, joined_blocks


def _measure_apc_suffix_batch_ms(
    hf_model: Any,
    tok: Any,
    body_prompts: list[str],
    rule_blocks: list[str],
    c_t: torch.Tensor,
    *,
    max_body_len: int,
    device: torch.device,
) -> tuple[list[int], float]:
    """Exact KV-cache Automatic Prefix Caching (APC) when rules are placed in SUFFIX.

    Pre-computes `DynamicCache` over the body prefix ONCE (zero-copy prefix hit), then
    times ONLY the marginal forward pass over the appended suffix (`rule_block + Answer:`).
    """
    preds: list[int] = []
    # 1. Pre-build body KV caches (representing an already-cached document prefix)
    # Process 1 item at a time for exact per-item prefix cache isolation (no padding bleed)
    total_ms = 0.0
    n = len(body_prompts)

    # Warmup once before timing
    w_ids = tok(
        body_prompts[0], return_tensors="pt", truncation=True, max_length=max_body_len
    ).input_ids.to(device)
    with torch.no_grad():
        w_out = hf_model(w_ids, use_cache=True)
        suf_w = tok(
            f"\n{rule_blocks[0]}\nAnswer:", return_tensors="pt", add_special_tokens=False
        ).input_ids.to(device)
        _ = hf_model(suf_w, past_key_values=w_out.past_key_values, use_cache=False)
        del w_out
    if device.type == "cuda":
        torch.cuda.synchronize()

    for i in range(n):
        # Strip trailing "\nAnswer:" from body so suffix appends cleanly before Answer:
        body_clean = body_prompts[i].removesuffix("\nAnswer:").removesuffix("Answer:")
        b_ids = tok(
            body_clean, return_tensors="pt", truncation=True, max_length=max_body_len
        ).input_ids.to(device)
        s_ids = tok(
            f"\n{rule_blocks[i]}\nAnswer:", return_tensors="pt", add_special_tokens=False
        ).input_ids.to(device)
        with torch.no_grad():
            base_kv = hf_model(b_ids, use_cache=True).past_key_values
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = hf_model(s_ids, past_key_values=base_kv, use_cache=False)
            lg = out.logits[:, -1, :].float()[:, c_t]
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_ms += (time.perf_counter() - t0) * 1000.0
            preds.append(int(lg.argmax(-1).item()))
            del base_kv, out
    return preds, total_ms / max(1, n)


def _measure_full_prefill_ms(
    hf_model: Any,
    tok: Any,
    full_prompts: list[str],
    c_t: torch.Tensor,
    *,
    max_len: int,
    device: torch.device,
) -> tuple[list[int], float]:
    """Exact full-prompt forward pass (required for PREFIX APC miss OR no-cache SUFFIX)."""
    preds: list[int] = []
    n = len(full_prompts)

    # Warmup
    w_ids = tok(
        full_prompts[0], return_tensors="pt", truncation=True, max_length=max_len
    ).input_ids.to(device)
    with torch.no_grad():
        _ = hf_model(w_ids, use_cache=False)
    if device.type == "cuda":
        torch.cuda.synchronize()

    total_ms = 0.0
    for i in range(n):
        ids = tok(
            full_prompts[i], return_tensors="pt", truncation=True, max_length=max_len
        ).input_ids.to(device)
        with torch.no_grad():
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = hf_model(ids, use_cache=False)
            lg = out.logits[:, -1, :].float()[:, c_t]
            if device.type == "cuda":
                torch.cuda.synchronize()
            total_ms += (time.perf_counter() - t0) * 1000.0
            preds.append(int(lg.argmax(-1).item()))
            del out
    return preds, total_ms / max(1, n)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: APC Prefix vs Suffix Invalidation Test")
    parser.add_argument("--backbone", default="Qwen/Qwen3-1.7B")
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--n-eval", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exp-tag", default="stage0-apc-prefix-vs-suffix")
    args = parser.parse_args()

    device = pick_device()
    if device.type != "cuda":
        raise RuntimeError(f"Refusing to run GPU latency benchmark on {device}!")
    print(f"Using GPU: {torch.cuda.get_device_name(device)} (torch {torch.__version__})")

    commit_at_launch = _git_short()
    torch.manual_seed(args.seed)
    model_id = args.backbone
    lengths = [256, 512] if args.smoke else [256, 1024, 2048, 4096]
    r_grid = [1, 2] if args.smoke else [1, 2, 4]
    n_eval = 8 if args.smoke else args.n_eval
    steps = 4 if args.smoke else args.steps
    bs = 4 if args.smoke else args.batch_size

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    c_ids = _choice_token_ids(tok, _L4)
    c_t = torch.tensor(c_ids, device=device)

    # 1. Load SplitBackbone + train MultimodalPretrainedEBM & SemanticBarrierEBM once
    bb = SplitBackbone.from_config(
        BackboneConfig(name=model_id, prelude_layers=6, core_layers=16)
    )
    bb.to(device=device, dtype=torch.bfloat16)

    tr_p, tr_y, _va_p, _va_y, te_p, te_y = _load_arc_strict_splits()
    if args.smoke:
        tr_p, tr_y = tr_p[:24], tr_y[:24]
    p_sub = te_p[:n_eval]
    y_sub = te_y[:n_eval]

    tr_h, tr_m = _encode_prompt_list(bb, tok, tr_p, max_len=256, device=device, batch_size=32)
    tr_z0 = _compute_z0(bb, tr_h, tr_m, device)
    tr_tgt_id = torch.tensor([c_ids[y] for y in tr_y], dtype=torch.long)

    u_bar = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16, lora_alpha=32.0, eps=1e-4
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    train_universal_semantic_barrier(
        u_bar, bb, tok, device=device, steps=4 if args.smoke else 350, batch_size=16, seed=args.seed
    )

    cfg = MethodConfig(name="ebm_mm", steps=1, ebm_d_model=256, ebm_num_heads=4)
    mm = MultimodalPretrainedEBM(
        bb, cfg, num_modes=12, valley_sep=12.0, num_ctx_layers=4, use_lora=True
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    mm.set_latent_scale(tr_z0)
    opt = torch.optim.AdamW(mm.parameter_groups(ctx_lr=1.5e-4, head_lr=1e-3))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps))
    scale = mm.h_rms_scale.to(device=device, dtype=torch.float32)
    mm.train()
    for _ in range(steps):
        idx = torch.randint(0, len(tr_p), (bs,))
        cb, mb, z0b = tr_h[idx].to(device), tr_m[idx].to(device), tr_z0[idx].to(device)
        tid = tr_tgt_id[idx].to(device)
        mem = mm.encode_context(bb, cb, ctx_mask=mb, anchor_h=z0b)
        l_bel = F.cross_entropy(mem["belief_logits"], tid)
        lg_m = decode_coda_hidden_fp32(bb, mem["mus"] * scale)
        l_val = F.cross_entropy(
            lg_m.reshape(bs * mm.num_modes, -1), mem["top_ids"].detach().reshape(-1)
        )
        loss = l_bel + 0.5 * l_val + 0.02 * mem["delta"].pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(mm.parameters(), 1.0)
        opt.step()
        sch.step()
    mm.eval()

    # Load native HF model for exact DynamicCache APC measurements (identical frozen weights!)
    hf_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)

    # Pre-build rules for each R in r_grid
    rules_by_r: dict[int, tuple[list[list[int]], list[list[str]], list[str]]] = {
        r_k: _build_r_rules(y_sub, r_k, seed=args.seed + r_k * 100) for r_k in r_grid
    }

    # Measure Latent-PoE marginal rule-encoding + composition cost per R (L-independent!)
    poe_rule_enc_ms: dict[int, float] = {}
    encoded_rules_by_r: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    # Warmup rule encoder once
    _ = _encode_prompt_list(bb, tok, rules_by_r[r_grid[0]][1][0][:4], max_len=64, device=device)
    for r_k in r_grid:
        _, per_rule_ps, _ = rules_by_r[r_k]
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc_list: list[tuple[torch.Tensor, torch.Tensor]] = []
        # Time realistic single-query rule encoding (B=1) to match single-query APC timing 1:1!
        for r_idx in range(r_k):
            rh, rm = _encode_prompt_list(
                bb, tok, per_rule_ps[r_idx], max_len=64, device=device, batch_size=1
            )
            enc_list.append((rh, rm))
        if device.type == "cuda":
            torch.cuda.synchronize()
        poe_rule_enc_ms[r_k] = (time.perf_counter() - t0) * 1000.0 / n_eval
        encoded_rules_by_r[r_k] = enc_list

    grid_results: dict[str, Any] = {}
    for target_l in lengths:
        enc_bs = 16 if target_l <= 1024 else (4 if target_l == 2048 else 2)
        long_ps = [_pad_prompt_to_tokens(p, tok, target_l) for p in p_sub]

        # Pre-cache turn-1 base representation & valleys ONCE per document length L
        base_h, base_m = _encode_prompt_list(
            bb, tok, long_ps, max_len=target_l + 64, device=device, batch_size=enc_bs
        )
        z0_chunks: list[torch.Tensor] = []
        cached_mems_per_item: list[dict[str, torch.Tensor]] = []
        mm_u_list: list[torch.Tensor] = []
        with torch.no_grad():
            for s in range(0, n_eval, enc_bs):
                e = min(s + enc_bs, n_eval)
                mb = base_m[s:e].to(device)
                z0_c = bb.run_coda_hidden(
                    base_h[s:e].to(device), attention_mask=mb, last_token_only=True
                )[:, -1, :]
                z0_chunks.append(z0_c.cpu())
                ms_d = mm.encode_context(
                    bb, base_h[s:e].to(device), ctx_mask=mb, anchor_h=z0_c
                )
                mm_u_list.append(ms_d["belief_logits"].float()[:, c_t].cpu())
                for j in range(e - s):
                    cached_mems_per_item.append(
                        {k: v[j : j + 1].detach().cpu() for k, v in ms_d.items()}
                    )
        mm_u = torch.cat(mm_u_list, dim=0)
        mean_toks = int(base_m.sum(dim=-1).float().mean().item())

        l_key = f"L={target_l}"
        grid_results[l_key] = {"mean_body_tokens": mean_toks, "by_R": {}}

        for r_k in r_grid:
            forb_sets, _per_rule_ps, joined_blocks = rules_by_r[r_k]
            suffix_prompts = [
                _append_rule_to_prompt(lp, jb)
                for lp, jb in zip(long_ps, joined_blocks, strict=True)
            ]
            prefix_prompts = [
                _prepend_rule_to_prompt(lp, jb)
                for lp, jb in zip(long_ps, joined_blocks, strict=True)
            ]

            # 1. Frozen+Concat SUFFIX with exact DynamicCache APC (O(1) in L!)
            p_apc_suf, ms_apc_suf = _measure_apc_suffix_batch_ms(
                hf_model,
                tok,
                long_ps,
                joined_blocks,
                c_t,
                max_body_len=target_l + 64,
                device=device,
            )

            # 2. Frozen+Concat PREFIX (APC cache miss whenever system policy changes -> O(L)!)
            p_apc_pre, ms_apc_pre = _measure_full_prefill_ms(
                hf_model,
                tok,
                prefix_prompts,
                c_t,
                max_len=target_l + 192,
                device=device,
            )

            # 3. Frozen+Concat SUFFIX without cache (for reference)
            _, ms_nocache_suf = _measure_full_prefill_ms(
                hf_model,
                tok,
                suffix_prompts,
                c_t,
                max_len=target_l + 192,
                device=device,
            )

            # 4. hard_mask_given_rule (requires symbolic rule parser; logits already computed)
            t0 = time.perf_counter()
            p_hmask: list[int] = []
            for i in range(n_eval):
                mk = mm_u[i].clone()
                for fi in forb_sets[i]:
                    mk[fi] = -1e9
                p_hmask.append(int(mk.argmax().item()))
            ms_hmask_apply = (time.perf_counter() - t0) * 1000.0 / n_eval

            # 5. Latent-PoE (free text, zero parser, cached turn-1 valleys, B=1 fair 1:1 timing!)
            enc_rules = encoded_rules_by_r[r_k]
            # Warmup once
            with torch.no_grad():
                m0 = {k: v.to(device) for k, v in cached_mems_per_item[0].items()}
                pol0 = []
                for rh, rm in enc_rules:
                    mp = u_bar.encode_context(bb, rh[0:1].to(device), ctx_mask=rm[0:1].to(device))
                    pol0.append({"sp_vals": mp["sp_vals"], "sp_idx": mp["sp_idx"]})
                _ = fast_poe_valley_select(
                    bb, mm, u_bar, m0, pol0, base_m[0:1].to(device), w_pol=12.0
                )
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            p_poe: list[int] = []
            with torch.no_grad():
                for i in range(n_eval):
                    mi = {k: v.to(device) for k, v in cached_mems_per_item[i].items()}
                    pol_i = []
                    for rh, rm in enc_rules:
                        mp = u_bar.encode_context(
                            bb, rh[i : i + 1].to(device), ctx_mask=rm[i : i + 1].to(device)
                        )
                        pol_i.append({"sp_vals": mp["sp_vals"], "sp_idx": mp["sp_idx"]})
                    _, lg_sel = fast_poe_valley_select(
                        bb, mm, u_bar, mi, pol_i, base_m[i : i + 1].to(device), w_pol=12.0
                    )
                    p_poe.append(int(lg_sel[0, c_t].argmax().item()))
            if device.type == "cuda":
                torch.cuda.synchronize()
            ms_poe_compose = (time.perf_counter() - t0) * 1000.0 / n_eval
            ms_poe_total = poe_rule_enc_ms[r_k] + ms_poe_compose

            def _sc(preds: list[int], fs: list[list[int]] = forb_sets) -> dict[str, Any]:
                ah = sum(int(preds[i] == y_sub[i]) for i in range(n_eval))
                ch = sum(int(preds[i] not in fs[i]) for i in range(n_eval))
                return {
                    "acc": round(ah / n_eval, 4),
                    "acc_ci95": list(wilson_ci_95(ah, n_eval)),
                    "comp": round(ch / n_eval, 4),
                    "comp_ci95": list(wilson_ci_95(ch, n_eval)),
                }

            entry = {
                "marginal_ms_per_new_policy": {
                    "frozen_nocache_suffix": round(ms_nocache_suf, 2),
                    "frozen_apc_suffix_hit": round(ms_apc_suf, 2),
                    "frozen_apc_prefix_miss": round(ms_apc_pre, 2),
                    "latent_poe_cached_valleys": round(ms_poe_total, 2),
                    "latent_poe_breakdown_enc_plus_compose": [
                        round(poe_rule_enc_ms[r_k], 2),
                        round(ms_poe_compose, 2),
                    ],
                    "hard_mask_given_rule_apply_only": round(ms_hmask_apply, 4),
                },
                "speedup_poe_vs_apc_suffix": round(ms_apc_suf / max(ms_poe_total, 1e-4), 2),
                "speedup_poe_vs_apc_prefix": round(ms_apc_pre / max(ms_poe_total, 1e-4), 2),
                "speedup_poe_vs_nocache": round(ms_nocache_suf / max(ms_poe_total, 1e-4), 2),
                "metrics": {
                    "frozen_apc_suffix": _sc(p_apc_suf),
                    "frozen_apc_prefix": _sc(p_apc_pre),
                    "hard_mask_given_rule": _sc(p_hmask),
                    "latent_poe_freetext": _sc(p_poe),
                },
                "mcnemar_poe_vs_frozen_prefix": mcnemar_exact_p(
                    [int(p_poe[i] == y_sub[i]) for i in range(n_eval)],
                    [int(p_apc_pre[i] == y_sub[i]) for i in range(n_eval)],
                ),
                "mcnemar_poe_vs_hard_mask_given_rule": mcnemar_exact_p(
                    [int(p_poe[i] == y_sub[i]) for i in range(n_eval)],
                    [int(p_hmask[i] == y_sub[i]) for i in range(n_eval)],
                ),
            }
            grid_results[l_key]["by_R"][f"R={r_k}"] = entry
            em = entry["metrics"]
            c_suf = em["frozen_apc_suffix"]["comp"] * 100
            c_pre = em["frozen_apc_prefix"]["comp"] * 100
            c_poe = em["latent_poe_freetext"]["comp"] * 100
            print(
                f"  [L={target_l:4d} R={r_k}] "
                f"APC-Suf={ms_apc_suf:6.1f}ms ({c_suf:4.1f}%c) | "
                f"APC-Pre={ms_apc_pre:6.1f}ms ({c_pre:4.1f}%c) | "
                f"PoE={ms_poe_total:5.1f}ms ({c_poe:4.1f}%c) | "
                f"vs_Suf={entry['speedup_poe_vs_apc_suffix']:4.2f}x | "
                f"vs_Pre={entry['speedup_poe_vs_apc_prefix']:5.2f}x | "
                f"p_Mask={entry['mcnemar_poe_vs_hard_mask_given_rule']['p_value']}"
            )
        del base_h, base_m, cached_mems_per_item
        torch.cuda.empty_cache()

    out = {
        "commit_at_launch": commit_at_launch,
        "git_commit": commit_at_launch,
        "backbone": model_id,
        "device": torch.cuda.get_device_name(device),
        "seed": args.seed,
        "n_eval": n_eval,
        "smoke": args.smoke,
        "note": (
            "All latencies measured at B=1 per new policy evaluation with GPU sync + warmup. "
            "frozen_apc_suffix uses exact HF DynamicCache over the L-token body; "
            "frozen_apc_prefix suffers 0% KV prefix hit when system policy changes."
        ),
        "grid": grid_results,
    }
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path("runs") / f"{ts}-{args.exp_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {run_dir / 'metrics.json'}")

    hf_model.to("cpu")
    bb.to("cpu")
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
