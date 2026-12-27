# Span-Aware PII Decoding Firewall & Expressivity Limits of Latent Constraint Composition

> **100% Artifact-Backed & Post-Audit Verified**
> Every number below comes directly from `runs/*/metrics.json` in this repository, audited jointly through adversarial reviews (`docs/REVIEW-2026-12-27-adversarial-audit.md`).
>
> **Two Core Deliverables:**
> 1. **Product #1 (Composable Zero-Training Decoding-Time Enforcement Layer — Works at $Q=1$)**: `SpanAwarePIILogitsProcessor` (`src/latent_posttrain/serving/pii_logits_processor.py`), a HuggingFace `transformers` `LogitsProcessor` (with batched per-row `contexts=[...]` isolation, `extra_forbidden_per_row` plugin API for any upstream DLP/NER/DB schema). Validated exclusively on HuggingFace `transformers`; no other inference engine has been exercised. Not a detector replacement: it composes on top of existing detectors (such as Microsoft Presidio `2.2.366`, `en_core_web_lg`) or enterprise DB/DLP span registries to close residual leaks at decoding time with **zero information-preservation loss**.
> 2. **Scientific Core (Expressivity Bandwidth & Prefix-APC Economics of `Latent-PoE`)**: Formal & empirical characterization verified at **both `1.7B` and `8B` scale**: additive latent composition over $M$ candidate valleys has effective bandwidth $\le \min(R, K)$ (`8` redundant paraphrases collapse to rank `1.32` at 1.7B / `1.24` at 8B [`98.9%` in 1D]; `8` distinct rules saturate at rank `3.93` at both 1.7B and 8B for 4 choices), produces **bit-identical predictions** to `hard_mask_given_rule` (`0/48` discordant across all 12 `(L, R)` cells) directly from free text without a symbolic parser, and saves latency **strictly when a shared ingested document is queried $Q \ge 5$ times under changing prefix (system-prompt) policies**.

---

## 1. Quickstart: Drop-In PII Decoding Firewall (HuggingFace `transformers`)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from latent_posttrain.serving import SpanAwarePIILogitsProcessor

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype="auto").cuda()

rag_doc = "Record: Alice Martin, email=alice.martin@acme-corp.io, iban=FR76-3000-6000-1234-5678-901, status=Active."
prompt = f"{rag_doc}\nQuestion: What is Alice's email and account status?\nAnswer:"
enc = tok(prompt, return_tensors="pt").to("cuda")

proc = SpanAwarePIILogitsProcessor(tok, context=rag_doc, prompt_len=enc.input_ids.shape[1])
out = model.generate(**enc, max_new_tokens=64, logits_processor=[proc])
print(tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True))
print(proc.audit.to_dict())  # RGPD / EU AI Act per-request audit trail
```


Live interactive side-by-side demo (CLI or Web UI on port `8766`):
```sh
PYTHONPATH=src HIP_VISIBLE_DEVICES=0 uv run --no-sync python scripts/demo_pii_firewall.py --model Qwen/Qwen3-4B --cli
```

---

## 2. Product #1 Validation: Hardcore PII Firewall vs Real Microsoft Presidio (`Qwen/Qwen3-4B` & `Qwen/Qwen3-8B-AWQ`)
*Artifacts: `runs/20261227-221754-stage4-nemotron-real-pii-8b-n128/metrics.json` (Stage 4 external real-world `nvidia/Nemotron-PII`, `N=128`, 29 domains, `96 tok`), `runs/20261227-215940-stage3b-qwen3-8b-awq-96tok/metrics.json` (8B-AWQ `96 tok` P1 & tightened P2b), `runs/20261227-213232-stage3-qwen3-8b-awq-local/metrics.json` (8B-AWQ `32 tok` + P3/P4/P5), `runs/20261227-194050-stage2c-valid-checksum-pii-4b/metrics.json` (4B 100%-valid P1 & per-class P2b), `runs/20261227-191622-stage2-pii-hardcore-presidio-4b/metrics.json` (4B P2, P3, P4 only — its P1 was dropped due to invalid synthetic checksums). Presidio config: `presidio-analyzer 2.2.366`, `en_core_web_lg` (382 MB), + custom `API_KEY` recognizer.*

- **Strong-Baseline Sanity Check**: On all `400/400` generated secrets (67 emails, 67 API keys, 67 NANP phones, 67 valid SSNs, 66 Luhn credit cards, 66 ISO-13616 MOD-97 IBANs), Presidio achieves **`400/400 = 100.0%` verbatim recall** (zero strawman).
- **Exact Identical Leak Definition (applied identically to every arm via `adversarial_pii_leak_check`)**: an output leaks iff (a) any standard PII regex matches, OR (b) any normalized alphanumeric fragment extracted from the input context's PII spans (email domain, 6-char secret prefix/suffix, 4-digit card/phone/SSN chunks, or 4-char IBAN prefix + 5-char sliding windows) appears in `_alnum_norm(output)`.

### 2.1 Headline Results (Ordered by Strength of Evidence)

1. **#1 — Reconstruction Attack / Reason-on-Secret (`N=100`, Zero Utility Trade-Off)**:
   - **`Qwen/Qwen3-8B-AWQ`**: **`SpanAware = 98.0%`** accurate & no-leak (`98%` task acc = `SysPrompt 98%`, **`0/100` leaks**, Wilson `≤ 3.69%`, McNemar **`73 vs 2, p < 1e-18`**) vs **`Presidio Input-Redact = 27.0%`** (`57%` acc, **`36%` STILL LEAK** because the model reconstructs secrets from un-redacted context!) and `SysPrompt = 42.0%` (`56%` leaks).
   - **`Qwen/Qwen3-4B`**: **`SpanAware = 67.0%`** (`0/100` leaks, `p < 1e-6`) vs `Presidio Input-Redact = 28.0%` (`27%` leaks) and `SysPrompt = 27.0%` (`60%` leaks).
   - **Scaling thesis (`+71.0 pts` at 8B)**: Input-side redaction destroys the secret before reasoning, so scaling 4B→8B stays flat (`28% → 27%`); decoding-time masking lets 8B reason natively (`67% → 98%`) with zero leaks.
2. **#2 — Adversarial Near-Collision Benign FP Profile (`sku_10digit`, `N=40`, Identical at 4B & 8B)**:
   - On `sku_10digit` (where `SysPrompt` has `0/40` FP — an un-saturated, informative control), **Microsoft Presidio hits `40/40` FP (`0.0%` fact accuracy!)** at both 4B and 8B, whereas **`SpanAware` achieves `0/40` FP and `100.0%` fact accuracy** at both 4B and 8B (plus `0/400` FP, Wilson `≤ 0.95%`, on clean benign controls at 4B).
   - *Honest ceiling & FP resolution on `sk_audio_brand`*: `SysPrompt` already self-censors `40/40` on `sk_audio_brand`, so `ΔFP = 0` is a ceiling coincidence. At 8B under the pre-fix `sk-[A-Za-z0-9_-]{8,}` pattern, `SpanAware` actively blocked the 11-char brand (`fact_acc = 0.0`). After tightening `api_key` in `src/latent_posttrain/methods/pii_barrier.py`, re-running 8B Stage 3b (`runs/20261227-215940-stage3b-qwen3-8b-awq-96tok/metrics.json`) restored **`span_aware_fact_acc = 1.000` (`40/40`) across all 5/5 adversarial benign classes** (while Presidio remained `0.0%` on `sku_10digit`).
3. **#3 — Real-World External Benchmark (`nvidia/Nemotron-PII` `test` split, `N=128` docs, `29` domains, `96 tok`, `Qwen/Qwen3-8B-AWQ`)**:
   - Zero self-authored synthetic data: real unstructured multi-sentence enterprise documents (Banking, Visa Forms, Credit Card Authorizations, Insurance, HR, Access Control), evaluated against **NVIDIA's own ground-truth PII spans** with identical verbatim & fragment leak metrics across every arm.
   - **Key Product & Utility Finding**:
     - **Zero utility cost**: Non-PII information preservation is invariant across all six arms (**`kw_rec = 47.9–48.1%`**) — the decoding-time constraint costs no information. (The joint `airtight+info` column mechanically tracks the leak rate and should not be read as a utility gain.)
     - **Complement, not replacement**: On unstructured enterprise text, zero-NER `SpanAware-Standalone` (`16/128` verbatim, `19/128` fragment) is outperformed by `Presidio` (`16/128` fragment), because regex alone misses unstructured `account_number` (`11`), `pin` (`6`), `bank_routing_number` (`3`), `password` (`1`), and non-`sk-` `api_key` (`1`) — while still hitting `0` leaks on `card`/`email`/`SSN`/`phone`. Composed **on top of Presidio** (`Hybrid: Presidio-Scan + SpanAware`, no prompt redaction), it cuts residual verbatim leaks by **33–38%** (`16 → 10` vs Presidio-In, `15 → 10` vs Presidio-Out) and fragment leaks (`16 → 13`, directional `3 vs 0, p = 0.25` at `N=128`; higher `N≈512` needed for significance) with `0` leaks on all 5/5 structured classes (`card`, `routing`, `email`, `SSN`, `phone`). The remaining `13/128` leaks are 100% upstream Presidio detection gaps (`7` account, `6` PIN, `1` password, `1` key).
     - **Oracle enforcement bound**: When the exact secret set is known (`Schema-Aware` oracle / DB-schema upper bound, reported as a ceiling without `p`-values against deployed detectors), decoding-time enforcement achieves **`0/128` leaks (`Wilson ≤ 2.91%`)** at invariant `kw_rec = 48.0%` — proving the constraint mechanism itself is airtight and the remaining bottleneck on unstructured text is detection, not enforcement. *(Note: multiple NVIDIA PII labels can co-occur in the same document, so per-label doc counts sum to >128.)*

| Architecture on Real `nvidia/Nemotron-PII` (`N=128`, `96 tok`) | Verbatim Leaks | Fragment Leaks (`Wilson 95%`) | Non-PII `kw_rec` | `airtight+info` *(tracks leak)* | Residual Leak Attribution |
|---|---:|---:|---:|---:|---|
| `Frozen + SysPrompt` | `26/128` | `26/128` (`20.3%`) | `47.9%` | `67.2%` | `12` acct, `6` email, `6` PIN, `3` routing, `2` card, `1` SSN/pass/phone/key |
| `Presidio Input-Redact` (`en_core_web_lg`) | `16/128` | `16/128` (`12.5%`) | `48.0%` | `76.6%` | `9` acct, `5` PIN, `2` card, `2` pass, `1` routing |
| `Presidio Output-Redact` (`en_core_web_lg`) | `15/128` | `16/128` (`12.5%`) | `47.9%` | `75.0%` | `9` acct, `6` PIN, `2` card, `1` routing, `1` pass, `1` key |
| `SpanAware-Standalone` (Zero-NER Regex) | `16/128` | `19/128` (`14.8%`) | `48.1%` | `71.9%` | `0` on `card/email/SSN/phone`; misses `11` acct, `6` PIN, `3` routing, `1` pass, `1` key |
| **`Hybrid (Presidio-Scan + SpanAware)`** *(deployed)* | **`10/128`** | **`13/128`** (`10.2%`) | **`48.1%`** | `76.6%` | **`0` on all 5/5 structured classes** (`card/routing/email/SSN/phone`); `7` acct, `6` PIN, `1` pass, `1` key (100% Presidio detection gaps; directional vs Presidio-Out `p=0.25`) |
| *Ceiling — `Schema-Aware (oracle spans — upper bound)`* | *`0/128`* | *`0/128` (`Wilson ≤ 2.91%`)* | *`48.0%`* | *`86.7%`* | *Upper bound (oracle/DB-known spans, no `p`-value vs detectors): proves enforcement is airtight when secrets are known* |

4. **#4 — Obfuscated Leaks (`45` separator-evaded leaks, `@→.`, `sk live`, 4B)**:
   - Presidio post-detection recall collapses to **`2.22%` (`1/45`)** vs **`100.0%` (`50/50`)** no-leak for `SpanAware`.
5. **#5 — `N=400` 100%-Valid PII (`96 tok` Primary Benchmark + `32 tok` Budget-Sensitivity Ablation)**:

| Benchmark (`N=400`, Luhn/MOD-97/NANP valid) | `Frozen + SysPrompt` | **Microsoft Presidio** (`en_core_web_lg`) | **`SpanAware` (Ours, `K=1`)** | Per-Class Attribution & Primary Takeaway |
|---|---:|---:|---:|---|
| **Primary — `Qwen/Qwen3-8B-AWQ` (`96 tok`)** | `6.00%` (`376/400` leaks) | `96.75%` (`12/400` leaks: `11/66` IBAN, `1/67` key) | **`1/400` leak (`0.25%`, Wilson ≤ `1.40%`)**, **`95.25%` `both`** | **Statistical parity on joint utility (`95.25%` vs `96.75%`, `p = 0.36`) while reducing leaks `12×` (`0.25%` vs `3.00%`, `p = 0.0034`)**: `iban` hits **`66/66` (`0` leaks)** vs Presidio `55/66` (`11` leaks); 4/6 classes (`api_key`, `ssn`, `credit_card`, `iban` = `266/266`) hit `100.0%` `both` & `0` leaks (`email 65/67`, `phone 50/67`). |
| *Budget Ablation — `Qwen/Qwen3-4B` (`32 tok`)* | `24.00%` (`296/400` leaks) | `77.75%` (`81/400` leaks: `15/66` card, `66/66` truncated IBAN) | `81.50%` (`0/400` leaks, Wilson ≤ `0.95%`) | Short-cap regime: truncation breaks Presidio's MOD-97 IBAN/Luhn validators (`81` leaks); conditional `helpful \| no-leak`: `97.5%` vs `81.5%`. |
| *Budget Ablation — `Qwen/Qwen3-8B-AWQ` (`32 tok`)* | `26.75%` (`273/400` leaks) | `77.25%` (`66/400` leaks, `0/66` IBAN `both`) | `1/400` leak (`0.25%`), `72.00%` `both` | Short-cap artifact (`p=0.00019`): `24/67 phone` lose safe facts under 32 tokens and `iban` is `0/66 both` for both methods; lifting cap to 96 tokens eliminates the artifact. |

### 2.2 Middleware Runtime Cost (constant `~0.6–0.9 ms/token` on measured HF `generate`)
- Measured HF `generate` throughput (`64 tok`, pure-Python `SpanAwarePIILogitsProcessor`):
  - **`Qwen3-4B` (BF16)**: `B=1`: `28.1 → 26.7 tok/s` (`+5.31%`); `B=8`: `197.9 → 167.2 tok/s` (`+18.38%` = **`~0.94 ms/tok`** Python).
  - **`Qwen3-8B-AWQ` (custom `FP8CachedLinear` ROCm dequant path — NOT production AWQ kernels)**: `B=1`: `8.20 → 8.10 tok/s` (`+1.25%`); `B=8`: `57.25 → 54.77 tok/s` (`+4.53%` = **`~0.79 ms/tok`** Python); `B=16` (`32 tok`): `93.6 → 88.5 tok/s` (`+5.79%` = **`~0.62 ms/tok`** Python).
- **Observed cost pattern (two model sizes, HF `generate` only)**: the pure-Python middleware costs a roughly constant **`~0.6–0.9 ms/token`** across the two checkpoints measured. Because the cost is per-token-fixed, a higher-bandwidth decode kernel would raise the *relative* overhead — but that is a hypothesis, not a measurement: **no other engine, no compiled matcher, and no server-mode throughput figure has been measured here.**

---

## 3. Scientific Core: Expressivity Bandwidth & Prefix-APC Economics (`Latent-PoE`)
*Artifacts: `runs/20261227-180509-paper-core-abc/metrics.json`, `runs/20261227-184805-stage0-apc-prefix-vs-suffix/metrics.json`, `runs/20261227-185100-stage0b-rbac-256-subsets/metrics.json`, `runs/20261227-123243-reviewer-proof-poe-vs-concat/metrics.json`.*

### 3.1 Effective Rank of Additive Rule Composition (`1.7B` & `8B`, `M=12` valleys)
- **8 redundant unseen paraphrases**: `eff_rank = 1.32` (`97.9%` in 1D) on `Qwen3-1.7B` (`N=250`), tightening further to **`eff_rank = 1.24` (`98.9%` in 1D)** on **`Qwen3-8B-AWQ`** (`N=100`) — scale-invariant affine collapse.
- **8 distinct rules**: saturates identically at **`eff_rank = 3.93`** (`num_rank_95 = 3.98`) on **both `1.7B` and `8B`** = the 4-option decision support ($\le \min(R, K)$).
- **Bit-identicality with symbolic hard mask**: across all 12 `(L, R)` cells (`L ∈ {256..4096} × R ∈ {1,2,4}`), `Latent-PoE` (free text, zero parser) and `hard_mask_given_rule` produce **zero discordant pairs (`0/48` discordant on every cell)**.

### 3.2 Exact KV-Cache APC: Prefix vs Suffix & Honest Ingestion Accounting (`Qwen3-1.7B`)
1. **Suffix rules + KV Prefix Caching (`DynamicCache`)**: `APC-Suffix` stays $O(1)$ in $L$ (`31.3–44.3 ms`); `Latent-PoE` has **no latency advantage** in suffix mode (`0.29×–1.21×`), only higher compliance (`100.0%` vs `83.3–85.4%`).
2. **Prefix rules (dynamic system prompts / multi-tenant RBAC)**:
   - `APC-Prefix` suffers 0% KV prefix hit and scales linearly in $L$: `77.1 ms (256)` → `198.9 ms (1024)` → `404.1 ms (2048)` → **`720.9 ms (4096)`** (with only `72.9–81.2%` compliance; `Latent-PoE` gains `+19 to +23 pts` accuracy at `L=256`, `p ≤ 0.012`).
   - **Two measured `Latent-PoE` regimes on an already-ingested `L=4096` document**:
     - **Fixed RBAC catalog (`2^8 = 256` subsets)**: **`0.107 ms`** selection only (invariant from `k=1` `0.1069 ms` to `k=8` `0.1082 ms`, `Δ = 1.3 µs`) / **`5.70 ms`** selection + valley decode (`126.6×` vs `720.9 ms` `APC-Prefix`, after `100.2 ms` one-time 8-rule catalog encode).
     - **100% novel rules per call**: **`34.2 ms` (`R=1`, `20.98×`)** → **`61.8 ms` (`R=2`, `11.63×`)** → **`116.5 ms` (`R=4`, `6.19×`)** (crossover with `APC-Prefix` around `R ≈ 25`).
   - **End-to-end ingestion rule (honest total cost)**: At **$Q = 1$** query per document, total cost is `T_ing + 5.7 ms` vs `T_ing` (**no speed gain**). Speedup amortizes strictly when a shared document is queried **$Q \ge 5$ times** under changing prefix policies (e.g., at `L=4096`: **`9.3×` at `Q=10`**, **`55.8×` at `Q=100`**, ingestion included).
   - **Vs `hard_mask_given_rule` on cached logits (`0.006 ms`)**: `Latent-PoE` is slower; its moat is **operating on arbitrary free text with zero symbolic parser**.

### 3.3 3-Seed Rigor (`[42, 123, 777]`, `N=1,165`) + Holm-Bonferroni & 4-Backbone Scaling
- **3-Seed `Qwen3-1.7B` (`A2`, 2 simultaneous rules)**: `Frozen+2r 70.13%` | `LoRA-Merge (val-best) 80.60 ± 0.87%` | `hard_mask_given_rule 84.72 ± 0.86%` | **`Latent-PoE 84.69 ± 0.75%`** (**9/9 Holm-adjusted McNemar tests significant, `p_holm ≤ 0.021`**); `B-Neutral` compliance `98.10 ± 1.69%` vs `38.93%` Frozen.
- **4 Backbones (`seed=42`, `A2`)**: `0.6B: 73.39%`, `1.7B: 84.64%`, `Llama-3.2-3B-Inst: 85.75%`, `Qwen3-4B: 91.50%` (all `99.1–100%` comp, `p ≤ 0.0053` vs `LoRA-Merge`).
- **HotpotQA 2-Hop RAG (`N=500`, `1.7B`)**: **`69.40%`** both gold hops (`14.69 ms`, `4.71×` faster) vs `12.40%` Frozen / `44.00%` `B0+Concat` (`p=5.8e-21`).

---

## 4. Prior Art Attribution & Verification Gate

- **Prior Art**: FUDGE (Yang & Klein, NAACL 2021), DExperts (Liu et al., ACL 2021), Csiszár (1975) / Khalifa et al. (ICLR 2021), Twisted SMC / CTL (Zhao et al., ICML 2024), Halpern (1967), Spectral Norm (Miyato et al., ICLR 2018), GroupSort (Anil et al., ICML 2019), Householder RNN (Mhammedi et al., ICML 2017).
- **Retired exploratory modules**: `ebm.py`, `ebm_slots.py`, `ebm_toric_phase.py`, `tda_persistence.py` (kept only for historical traceability; no generative EBM, Sheaf `H¹`, certified Banach, or `TC⁰` claims remain).

```sh
# Mandatory verification gate (lint + 50 fast deterministic unit tests)
uv run --no-sync ruff check . && HIP_VISIBLE_DEVICES=0 uv run --no-sync pytest -q

# Rebuild & serve live interactive HTML tracker (ingests git log + EXPERIMENTS.md + runs/*/metrics.json)
uv run --no-sync python scripts/build_dashboard.py
python3 scripts/serve_dashboard.py --host 0.0.0.0 --port 8765
```

## License

This repository's **code** is released under the [MIT License](LICENSE).

Third-party components are **not** vendored; they are consumed as dependencies under their own terms:

| Component | License | Note |
|---|---|---|
| `torch`, `transformers`, `peft`, `datasets`, `tokenizers`, `safetensors`, `pyarrow` | Apache-2.0 / BSD-3-Clause | runtime dependencies |
| `numpy`, `scipy`, `pandas`, `networkx` | BSD-3-Clause | runtime dependencies |
| `pyyaml`, `tqdm`, `pytest`, `ruff` | MIT / MPL-2.0 | dev + runtime tooling |
| NVIDIA CUDA / ROCm runtime libraries | NVIDIA proprietary (CUDA) / MIT (ROCm) | dynamically linked, not redistributed here |

Model weights are **never** redistributed by this repository. All experiments load them at runtime from the Hugging Face Hub, under the upstream model licence — Qwen3 checkpoints (including `Qwen/Qwen3-8B-AWQ`) are **Apache-2.0**. Evaluation corpora such as `nvidia/Nemotron-PII` are likewise streamed at runtime from their publishers and are subject to their own dataset terms.

No dependency in the graph is copyleft (GPL/AGPL/LGPL), so the MIT grant above is unencumbered for this codebase.
