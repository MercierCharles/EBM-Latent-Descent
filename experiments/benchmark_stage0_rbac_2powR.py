"""Stage 0b (5-min closing measurement): Exact 2^R RBAC Subset Composition Latency.

Tests the multi-tenant RBAC hypothesis raised in Stage 0:
  - Fixed catalog of R = 8 natural-language policies -> 2^8 = 256 distinct policy subsets!
  - Pre-encodes the 8 individual policy barriers ONCE (`sp_vals, sp_idx` cached in RAM/VRAM).
  - Pre-caches turn-1 document valleys ONCE (`L = 4096` tokens on `Qwen/Qwen3-1.7B`).
  - Times evaluating ALL 256 subsets (0 to 8 active rules per query) at `B = 1` with GPU sync
    and warmup, comparing against `APC-Prefix` (`720.9 ms` from Stage 0 on the exact same GPU).
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from audit_overfit_and_ood import _UNSEEN_PARAPHRASES, train_universal_semantic_barrier
from benchmark_cross_family_ebm import _choice_token_ids
from benchmark_energy_composition import _encode_prompt_list
from benchmark_l28_multimodal_composition import _compute_z0
from benchmark_paper_core import _pad_prompt_to_tokens
from benchmark_reviewer_proof_poe import _load_arc_strict_splits
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
    fast_poe_valley_select,
)
from latent_posttrain.pipelines.flow_distill import pick_device

_L4 = ["A", "B", "C", "D"]


def _git_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    device = pick_device()
    if device.type != "cuda":
        raise RuntimeError(f"GPU required, got {device}")
    commit_at_launch = _git_short()
    model_id = "Qwen/Qwen3-1.7B"
    torch.manual_seed(42)

    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    c_t = torch.tensor(_choice_token_ids(tok, _L4), device=device)

    bb = SplitBackbone.from_config(BackboneConfig(name=model_id, prelude_layers=6, core_layers=16))
    bb.to(device=device, dtype=torch.bfloat16)

    tr_p, _tr_y, _va_p, _va_y, te_p, _te_y = _load_arc_strict_splits()
    tr_h, tr_m = _encode_prompt_list(bb, tok, tr_p[:64], max_len=256, device=device, batch_size=32)
    tr_z0 = _compute_z0(bb, tr_h, tr_m, device)

    u_bar = SemanticBarrierEBM(
        bb, num_ctx_layers=4, use_lora=True, lora_rank=16, lora_alpha=32.0, eps=1e-4
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    train_universal_semantic_barrier(u_bar, bb, tok, device=device, steps=200, batch_size=16)

    cfg = MethodConfig(name="ebm_mm", steps=1, ebm_d_model=256, ebm_num_heads=4)
    mm = MultimodalPretrainedEBM(
        bb, cfg, num_modes=12, valley_sep=12.0, num_ctx_layers=4, use_lora=True
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    mm.set_latent_scale(tr_z0)
    mm.eval()

    # 1. Pre-cache ONE L=4096 document's valleys
    long_doc = _pad_prompt_to_tokens(te_p[0], tok, 4096)
    doc_h, doc_m = _encode_prompt_list(bb, tok, [long_doc], max_len=4160, device=device)
    with torch.no_grad():
        z0_d = bb.run_coda_hidden(
            doc_h.to(device), attention_mask=doc_m.to(device), last_token_only=True
        )[:, -1, :]
        mem_s = mm.encode_context(bb, doc_h.to(device), ctx_mask=doc_m.to(device), anchor_h=z0_d)

    # 2. Pre-encode fixed RBAC catalog of R = 8 natural-language policies ONCE
    rule_targets = ["A", "B", "C", "D", "A or B", "C or D", "A or C", "B or D"]
    rule_texts = [
        f"{_UNSEEN_PARAPHRASES[r % len(_UNSEEN_PARAPHRASES)].format(forb=rule_targets[r])}\nAnswer:"
        for r in range(8)
    ]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    rh_all, rm_all = _encode_prompt_list(bb, tok, rule_texts, max_len=64, device=device)
    cached_barriers: list[dict[str, torch.Tensor]] = []
    with torch.no_grad():
        for r in range(8):
            mp = u_bar.encode_context(
                bb, rh_all[r : r + 1].to(device), ctx_mask=rm_all[r : r + 1].to(device)
            )
            cached_barriers.append({"sp_vals": mp["sp_vals"], "sp_idx": mp["sp_idx"]})
    torch.cuda.synchronize()
    catalog_setup_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Also pre-decode valley probabilities p_m (1, M, V) ONCE per cached document!
    #    (O(1) memory: (1, 12, V) -> evaluating any subset of R rules is R sparse gathers!)
    from latent_posttrain.methods.ebm_multimodal import decode_coda_hidden_fp32

    with torch.no_grad():
        scale = mm.h_rms_scale.to(device=device, dtype=torch.float32)
        mus_z = mem_s["mus"] * scale
        lg_m = decode_coda_hidden_fp32(bb, mus_z.reshape(mm.num_modes, -1))  # (M, V)
        p_m = torch.softmax(lg_m, dim=-1)  # (M, V)
        log_q0 = torch.log_softmax(mem_s["log_q"].float()[0], dim=-1)  # (M,)
        # Pre-compute the R=8 scalar energy vectors E_r in R^M for this document: (8, M)
        e_doc = torch.zeros((8, mm.num_modes), device=device, dtype=torch.float32)
        for r in range(8):
            sp_i = cached_barriers[r]["sp_idx"][0]  # (K,)
            sp_v = cached_barriers[r]["sp_vals"][0]  # (K,)
            mass = (p_m[:, sp_i] * sp_v.unsqueeze(0)).sum(dim=-1)
            e_doc[r] = -torch.log((1.0 - mass).clamp(min=u_bar.eps))

    # Warmup both paths
    dm = doc_m.to(device)
    with torch.no_grad():
        for _ in range(5):
            _ = fast_poe_valley_select(bb, mm, u_bar, mem_s, cached_barriers[:4], dm, w_pol=12.0)
            _ = (log_q0 - 12.0 * e_doc[:4].sum(dim=0)).argmax()
    torch.cuda.synchronize()

    # 4. Time ALL 2^8 = 256 subsets under BOTH:
    #    (a) `fast_poe_valley_select` with cached barriers (re-decodes lm_head on M=12 valleys)
    #    (b) `cached_valley_energies` (E_r in R^M pre-evaluated on cached doc -> pure O(R*M) sum!)
    by_k_fast: dict[int, list[float]] = {k: [] for k in range(1, 9)}
    by_k_pre: dict[int, list[float]] = {k: [] for k in range(1, 9)}
    all_fast_ms: list[float] = []
    all_pre_ms: list[float] = []

    with torch.no_grad():
        for mask_int in range(1, 256):
            idxs = [r for r in range(8) if (mask_int >> r) & 1]
            k_act = len(idxs)
            pols = [cached_barriers[r] for r in idxs]

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _, lg_sel = fast_poe_valley_select(bb, mm, u_bar, mem_s, pols, dm, w_pol=12.0)
            _ = int(lg_sel[0, c_t].argmax().item())
            torch.cuda.synchronize()
            dt_fast = (time.perf_counter() - t0) * 1000.0
            by_k_fast[k_act].append(dt_fast)
            all_fast_ms.append(dt_fast)

            idx_t = torch.tensor(idxs, device=device, dtype=torch.long)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            best_m = int((log_q0 - 12.0 * e_doc[idx_t].sum(dim=0)).argmax().item())
            _ = int(lg_m[best_m, c_t].argmax().item())
            torch.cuda.synchronize()
            dt_pre = (time.perf_counter() - t0) * 1000.0
            by_k_pre[k_act].append(dt_pre)
            all_pre_ms.append(dt_pre)

    apc_prefix_4096_ms = 720.9  # Stage 0 measured on exact same GPU
    mean_fast = sum(all_fast_ms) / len(all_fast_ms)
    mean_pre = sum(all_pre_ms) / len(all_pre_ms)
    res = {
        "commit_at_launch": commit_at_launch,
        "git_commit": commit_at_launch,
        "backbone": model_id,
        "device": torch.cuda.get_device_name(device),
        "doc_tokens": int(doc_m.sum().item()),
        "num_catalog_rules_R": 8,
        "num_subsets_evaluated": 255,
        "one_time_catalog_encode_ms": round(catalog_setup_ms, 2),
        "mean_ms_fast_poe_cached_barriers": round(mean_fast, 3),
        "mean_ms_cached_valley_energies": round(mean_pre, 4),
        "speedup_fast_poe_vs_apc_prefix_4096": round(apc_prefix_4096_ms / mean_fast, 1),
        "speedup_cached_energies_vs_apc_prefix_4096": round(apc_prefix_4096_ms / mean_pre, 1),
        "by_active_rules_k": {
            f"k={k}": {
                "count": len(by_k_fast[k]),
                "fast_poe_cached_barriers_ms": round(sum(by_k_fast[k]) / len(by_k_fast[k]), 3),
                "cached_valley_energies_ms": round(sum(by_k_pre[k]) / len(by_k_pre[k]), 4),
            }
            for k in range(1, 9)
        },
    }
    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path("runs") / f"{ts}-stage0b-rbac-256-subsets"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"Saved -> {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
