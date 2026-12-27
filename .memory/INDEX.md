---
type: index
updated: 2026-12-27
---

# Project Memory Index

## Architecture & Key Paths
- `src/latent_posttrain/backbone.py` — Unified frozen `SplitBackbone` (`Prelude -> Core -> Coda`), tied-weight-safe `offload_prefix_to_cpu()`, supports `tiny` CPU test backbone and HF `Qwen3`/`Llama`/`SmolLM2` in `bf16` + `sdpa`.
- `src/latent_posttrain/quant.py` — Pure-PyTorch AutoAWQ INT4 (`GEMM`) loader + in-place `W4A16`/`W3A16` RTN quantizer.
- `src/latent_posttrain/methods/`:
  - `pii_barrier.py` — **Product #1 core**: `AbstractPIIConstraint` (regex v1) + `SpanAwarePIIConstraint` (dynamic context PII extraction incl. Email/API-key/Phone/SSN/Card/IBAN + separator/truncation evasion suppression) + `adversarial_pii_leak_check`. Zero trainable params, works at $Q=1$.
  - `twisted_smc.py` — KV-cached single-prefill `DynamicCache` SMC (`kv_cached_twisted_smc_generate`, supports `K=1` fast streaming & `K=4..8` SMC; re-implements Zhao et al. ICML 2024 with fixed `psi_0` telescoping).
  - `ebm_multimodal.py` — `MultimodalPretrainedEBM`, `SemanticBarrierEBM` (free-text open-vocab barrier; FUDGE/DExperts family), `fast_poe_valley_select`.
  - `fisher_poe.py` — Discrete Gibbs tilt / I-projection (Csiszár 1975 / Khalifa et al. ICLR 2021) + JS dispersion diagnostics (Lin 1991). Note: discrete argmax equals `fast_poe_valley_select`; `gluing_gap > 0` even for redundant rules.
  - `certified_banach_od.py` — Halpern-anchored (`Halpern 1967`) + Spectral-Normalized (`Miyato 2018`) + GroupSort (`Anil 2019`) + Householder $\mathrm{O}(d)$ (`Mhammedi 2017`) recurrent ablation (anti-divergence stability up to `T=32`; power iteration is a lower bound on $\sigma_{\max}$).
  - `ebm.py`, `ebm_slots.py`, `ebm_toric_phase.py`, `tda_persistence.py` — `LEGACY` / retired exploratory modules (do not revive overclaims).
- `src/latent_posttrain/eval/metrics.py` — `wilson_ci_95`, `mcnemar_exact_p`, `holm_bonferroni_adjust`, `effective_energy_rank`, `compute_adaptive_ece`, `compute_brier_score`, `compute_auroc`.
- `experiments/` — Post-audit core scripts: `benchmark_paper_core.py`, `benchmark_stage0_apc_prefix_vs_suffix.py`, `benchmark_stage0_rbac_2powR.py`, `benchmark_stage2_pii_hardcore.py`, `benchmark_reviewer_proof_poe.py`.
- `scripts/build_dashboard.py`, `scripts/serve_dashboard.py` — Live auto-rebuilding HTML tracker (`docs/dashboard.html`, port 8765).

## Product & Scientific Realism Rules (Mandatory — Post-Audit)
1. **Always include ingestion cost $T_{\text{ing}}$ in end-to-end latency claims**:
   - At **$Q = 1$** (single query on a new document), `Latent-PoE` has **zero speed advantage** (`T_ing + 5.7ms` vs `T_ing`); its only benefit at $Q = 1$ is compliance (`100%` vs `75–81%`) without a symbolic parser.
   - Speedup only amortizes when the **same ingested document** is queried **$Q \ge 5$ times under changing prefix policies** (multi-tenant RBAC / shared RAG): total cost `T_ing + Q * 5.7ms` vs `Q * T_ing` (e.g. `9.3×` at `Q=10`, `55.8×` at `Q=100` on `L=4096`).
   - Always separate `selection only` (`0.107 ms`, invariant in $k$) from `selection + valley decode` (`5.70 ms`) and `novel rule encode` (`12.5 ms/rule`), and never compare `Latent-PoE` speed against `hard_mask_given_rule` on cached logits (`0.006 ms`).
2. **Product #1 = Decoding-time Span-Aware PII Firewall (`pii_barrier.py`)**:
   - Works at **$Q = 1$** on any unseen prompt, zero training, architecture-agnostic (dense or MoE).
   - Never report bare `0.0%` leak/FP rate; always report exact `0/N` with `wilson_ci_95` upper bound (`0/400 -> <= 0.95%` at 95% confidence).
   - Always benchmark against real **Microsoft Presidio** (`presidio-analyzer` + `presidio-anonymizer`) in all 3 modes: `detect_only`, `output_redact`, and `input_redact` (on Reason-on-Secret tasks).
3. **Never claim unarchived results**: every headline number must come directly from `runs/*/metrics.json` with `commit_at_launch`.

## Verified Hardware & Software Gotchas
- RX 7900 GRE host (`gfx1100`, ROCm 7.2.4, `gfx1100`, 16 GB VRAM) also has an iGPU (`GPU[1]`): **always export `HIP_VISIBLE_DEVICES=0`**.
- **Always use `uv run --no-sync`** so PyPI CUDA `torch` never overwrites `torch==2.14.1+rocm7.2`.
- **NEVER set `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`** when calling `offload_prefix_to_cpu()` / `restore_prefix()` on `torch==2.14.1+rocm7.2` — it silently corrupts weights (`max diff = 88.0` on 2nd round-trip vs `0.0` without it!).
- Never apply `lm_head(h)[:, -1, :]` over full sequence length `T`; always slice `h[:, -1, :]` before `final_norm` and `lm_head`.
- **Target Stage-3 Colab A100 models**: dense 8B first (`Qwen/Qwen3-8B` / `Llama-3.1-8B-Instruct` 4-bit), then optional zero-training PII demo on `unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit` & `unsloth/Muse-Glimmer-1.5-30B-unsloth-bnb-4bit`.

## Notes
- [[EXPERIMENTS]]
