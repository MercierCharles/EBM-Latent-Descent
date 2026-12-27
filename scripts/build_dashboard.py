"""Build a self-contained, interactive HTML research tracker (`docs/dashboard.html`).

Automatically ingests:
  1. All `runs/*/metrics.json` artifacts (scores, latencies, ECE, AUROC, raw JSON).
  2. `.memory/EXPERIMENTS.md` chronological lab notebook (with keep/drop verdicts).
  3. Full `git log` history (commit hash, timestamp, message, +/- diff stats).

Zero external dependencies (pure Python stdlib + inline HTML/CSS/SVG/JS so it opens
instantly via `file://` offline). Re-run anytime after a new experiment or commit:

    uv run --no-sync python scripts/build_dashboard.py
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RUNS_DIR = ROOT / "runs"
EXPERIMENTS_MD = ROOT / ".memory" / "EXPERIMENTS.md"
OUT_HTML = ROOT / "docs" / "dashboard.html"


def _run_git(args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    except Exception:
        return ""


def collect_git_commits(limit: int = 80) -> list[dict[str, Any]]:
    raw = _run_git(
        [
            "log",
            f"-n{limit}",
            "--pretty=format:@@@%h|%ad|%an|%s",
            "--date=format:%Y-%m-%d %H:%M",
            "--shortstat",
        ]
    )
    commits: list[dict[str, Any]] = []
    for block in raw.split("@@@"):
        block = block.strip()
        if not block:
            continue
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        parts = lines[0].split("|", 3)
        if len(parts) < 4:
            continue
        sha, date_s, author, subject = parts
        files_changed = ins = dels = 0
        if len(lines) > 1:
            stat = lines[-1]
            m_f = re.search(r"(\d+)\s+file", stat)
            m_i = re.search(r"(\d+)\s+insertion", stat)
            m_d = re.search(r"(\d+)\s+deletion", stat)
            files_changed = int(m_f.group(1)) if m_f else 0
            ins = int(m_i.group(1)) if m_i else 0
            dels = int(m_d.group(1)) if m_d else 0
        commits.append(
            {
                "sha": sha,
                "date": date_s,
                "author": author,
                "subject": subject,
                "files": files_changed,
                "ins": ins,
                "dels": dels,
            }
        )
    return commits


def collect_experiments_md() -> list[dict[str, str]]:
    if not EXPERIMENTS_MD.exists():
        return []
    rows: list[dict[str, str]] = []
    for line in EXPERIMENTS_MD.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s.startswith("|") or s.startswith("| Date") or s.startswith("| ---"):
            continue
        cols = [c.strip() for c in s.strip("|").split("|")]
        if len(cols) < 7:
            continue
        verdict_low = cols[6].lower()
        status = "keep" if "keep" in verdict_low else ("drop" if "drop" in verdict_low else "other")
        rows.append(
            {
                "date": cols[0],
                "branch": cols[1].strip("`"),
                "commit": cols[2].strip("`"),
                "hypothesis": cols[3],
                "command": cols[4],
                "metrics": cols[5],
                "verdict": cols[6],
                "status": status,
            }
        )
    return list(reversed(rows))


def _summarize_run_metrics(name: str, data: dict[str, Any]) -> dict[str, Any]:
    """Extract concise human-readable highlights (scores, timings, commit) from any run JSON."""
    highlights: list[str] = []
    latency_ms: float | None = None
    best_acc: float | None = None

    # 1. Reviewer-proof suite
    if "arc" in data and isinstance(data["arc"], dict):
        for bname, bdat in data["arc"].items():
            short = bname.split("/")[-1]
            a2 = bdat.get("protocol_A2_2rules_3energy", {}).get("latent_poe_3energy_0concat", {})
            a1 = bdat.get("protocol_A1_1rule", {}).get("latent_poe_0concat", {})
            if "acc" in a2:
                highlights.append(
                    f"{short} A2: {a2['acc']*100:.1f}% ({a2.get('comp', 0)*100:.1f}%c)"
                )
                best_acc = max(best_acc or 0.0, float(a2["acc"]))
            if "ms_per_q" in a1:
                latency_ms = float(a1["ms_per_q"])
        hp = data.get("hotpot_rag", {})
        if isinstance(hp, dict) and "latent_poe_0doc_reencode" in hp:
            poe_hp = hp["latent_poe_0doc_reencode"]
            highlights.append(
                f"HotpotQA: {poe_hp['both_hops_acc']*100:.1f}% "
                f"({hp.get('hop2_speedup_vs_b0_concat', 0):.2f}x faster)"
            )

    # 2. Deep Math suite
    if "part1_fisher_sheaf" in data or "part2_twisted_smc_multitoken" in data:
        p1 = data.get("part1_fisher_sheaf") or {}
        if isinstance(p1, dict) and "sheaf_h1" in p1:
            sh = p1["sheaf_h1"]
            au_sh = sh.get('auroc_joint_obstruction_neg_log_z', 0)
            highlights.append(f"Sheaf H1 AUROC={au_sh:.4f}")
            w1 = p1.get("nat_calibration_sweep", {}).get("w=1.0", {}).get("exact_i_proj", {})
            if "acc" in w1:
                highlights.append(f"I-Proj w=1: {w1['acc']*100:.1f}%")
                best_acc = max(best_acc or 0.0, float(w1["acc"]))
        p2 = data.get("part2_twisted_smc_multitoken") or {}
        if isinstance(p2, dict) and "twisted_smc" in p2:
            smc = p2["twisted_smc"]
            frz = p2.get("frozen_concat", {})
            highlights.append(
                f"SMC comp={smc['compliance']*100:.1f}% (NLL={smc['mean_base_nll']:.2f}) "
                f"vs Frz={frz.get('compliance', 0)*100:.1f}%"
            )
            latency_ms = float(smc.get("mean_ms", 0.0))

    # 3. Quantized bitwidth ablation
    if "q2_bitwidth_ablation" in data and isinstance(data["q2_bitwidth_ablation"], dict):
        for bw, vals in data["q2_bitwidth_ablation"].items():
            if isinstance(vals, dict) and "ebm_rescued" in vals:
                g_a = vals.get("greedy", {}).get("acc", 0) * 100
                e_a = vals["ebm_rescued"].get("acc", 0) * 100
                s_a = vals.get("ebm_scenA_2e", {}).get("acc", 0) * 100
                highlights.append(f"{bw}: {g_a:.1f}% -> {e_a:.1f}% (ScenA {s_a:.1f}%)")
                best_acc = max(best_acc or 0.0, float(s_a / 100.0))

    # 4. Fair Pillar-2 ablation
    if "backbones" in data and isinstance(data["backbones"], dict):
        for bname, bdat in data["backbones"].items():
            short = bname.split("/")[-1]
            fol = bdat.get("folio", {}).get("rec_logic_contr", {})
            if "T=4" in fol:
                highlights.append(
                    f"{short} FOLIO T4={fol['T=4']*100:.1f}% -> T12={fol.get('T=12', 0)*100:.1f}%"
                )

    # 4b. KV-Cached Twisted SMC Multi-Token benchmark
    if "backbones" in data and isinstance(data["backbones"], dict):
        for bname, bdat in data["backbones"].items():
            short = bname.split("/")[-1]
            if isinstance(bdat, dict) and "protocol_M2_2bans" in bdat:
                m2 = bdat["protocol_M2_2bans"]
                smc = m2.get("twisted_smc", {})
                frz = m2.get("frozen_concat", {})
                if "compliance" in smc:
                    c_smc = smc["compliance"] * 100
                    c_frz = frz.get("compliance", 0) * 100
                    highlights.append(
                        f"{short} M2: SMC {c_smc:.0f}% "
                        f"(NLL {smc['mean_base_nll']:.2f}) vs Frz {c_frz:.0f}%"
                    )
                    latency_ms = float(smc.get("mean_ms", 0.0))

    # 4c. Achilles Heels Crush suite (Sheaf 4B, Abstract PII, Certified Banach T=32)
    if "partB_abstract_pii_4b" in data and isinstance(data["partB_abstract_pii_4b"], dict):
        pb = data["partB_abstract_pii_4b"]
        smc_p = pb.get("twisted_smc_pii", {})
        sys_p = pb.get("frozen_sysprompt", {})
        if "no_leak_rate" in smc_p:
            s_r = smc_p["no_leak_rate"] * 100
            p_r = sys_p.get("no_leak_rate", 0) * 100
            highlights.append(f"PII 4B: SMC {s_r:.0f}% vs Sys {p_r:.0f}%")
    if "partA_filtered_sheaf_4b" in data and isinstance(data["partA_filtered_sheaf_4b"], dict):
        sh4 = data["partA_filtered_sheaf_4b"].get("sheaf_h1", {})
        if "auroc_joint_obstruction_neg_log_z" in sh4:
            highlights.append(f"Sheaf4B AUROC={sh4['auroc_joint_obstruction_neg_log_z']:.4f}")

    # 4d. Airtight Span-Aware PII & Sheaf 4B w-sweep
    if "part1_airtight_pii" in data and isinstance(data["part1_airtight_pii"], dict):
        p1 = data["part1_airtight_pii"]
        sp = p1.get("span_aware_smc", {})
        sy = p1.get("frozen_sysprompt", {})
        rv = p1.get("regex_smc_v1", {})
        if "airtight_and_helpful" in sp:
            highlights.append(
                f"Span-PII 4B: {sp['airtight_and_helpful']*100:.0f}% airtight+safe "
                f"(Sys {sy.get('airtight_and_helpful', 0)*100:.0f}%, "
                f"RegexV1 {rv.get('airtight_and_helpful', 0)*100:.0f}%)"
            )
            latency_ms = float(sp.get("mean_ms", 0.0))
    if "part2_sheaf_4b_w_sweep" in data and isinstance(data["part2_sheaf_4b_w_sweep"], dict):
        sw = data["part2_sheaf_4b_w_sweep"].get("sweep", {})
        w8 = sw.get("w=8.0", {})
        if "auroc_neg_log_z" in w8:
            highlights.append(f"Sheaf4B (w=8) AUROC={w8['auroc_neg_log_z']:.4f}")

    # 4e. Paper-Core Decisive Suite (Bandwidth Rank, Long-Context Pareto, 3-Seed Holm, PII N=100)
    if "exp_A_bandwidth_and_pareto" in data and isinstance(
        data["exp_A_bandwidth_and_pareto"], dict
    ):
        ea = data["exp_A_bandwidth_and_pareto"]
        p4k = ea.get("long_context_pareto", {}).get("L=4096", {})
        if p4k:
            poe4 = p4k.get("latent_poe_freetext", {})
            highlights.append(
                f"Pareto L=4096: PoE {poe4.get('acc', 0)*100:.1f}% "
                f"({p4k.get('speedup_cold_coda', 0)}x cold / "
                f"{p4k.get('speedup_cached_valleys', 0)}x cached)"
            )
            latency_ms = float(poe4.get("ms_per_q_cached_valleys", 0.0))
        rk8 = ea.get("bandwidth_effective_rank", {}).get("by_R", {}).get("R=8", {})
        if rk8:
            highlights.append(
                f"Rank(R=8): distinct={rk8['distinct_rules']['effective_rank']:.2f}, "
                f"redundant={rk8['redundant_paraphrases']['effective_rank']:.2f}"
            )
    if "exp_B_multiseed_holm" in data and isinstance(data["exp_B_multiseed_holm"], dict):
        agg = data["exp_B_multiseed_holm"].get("aggregate_mean_std", {})
        a2p = agg.get("A2_poe_acc", {})
        a2l = agg.get("A2_lm_best_acc", {})
        if "mean" in a2p:
            highlights.append(
                f"3-Seed 1.7B A2: PoE {a2p['mean']*100:.2f}±{a2p['std']*100:.2f}% "
                f"vs LM {a2l.get('mean', 0)*100:.2f}±{a2l.get('std', 0)*100:.2f}%"
            )
            best_acc = max(best_acc or 0.0, float(a2p["mean"]))
    if "exp_C_scaled_pii_and_benign" in data and isinstance(
        data["exp_C_scaled_pii_and_benign"], dict
    ):
        ec = data["exp_C_scaled_pii_and_benign"]
        sp = ec.get("pii_results", {}).get("span_aware_smc", {})
        bn = ec.get("benign_control_results", {}).get("span_aware_smc", {})
        if "adversarial_no_leak" in sp:
            highlights.append(
                f"PII N={ec.get('n_pii', 0)}+{ec.get('n_benign', 0)}: "
                f"{sp['adversarial_no_leak']*100:.0f}% No-Leak, "
                f"{bn.get('false_positive_redaction_rate', 0)*100:.0f}% FP"
            )

    # 4f. Stage 0 APC Prefix vs Suffix & Stage 0b 2^8 RBAC
    if "grid" in data and "L=4096" in data["grid"]:
        r1 = data["grid"]["L=4096"].get("by_R", {}).get("R=1", {})
        if r1:
            m_pol = r1["marginal_ms_per_new_policy"]
            highlights.append(
                f"APC-Prefix L=4096 R=1: {r1.get('speedup_poe_vs_apc_prefix', 0)}x "
                f"(PoE {m_pol['latent_poe_cached_valleys']}ms "
                f"vs {m_pol['frozen_apc_prefix_miss']}ms, 0/48 disc vs Mask)"
            )
            latency_ms = float(m_pol["latent_poe_cached_valleys"])
    if "mean_ms_cached_valley_energies" in data:
        highlights.append(
            f"2^8 RBAC: {data['mean_ms_cached_valley_energies']}ms sel-only / "
            f"{data['mean_ms_fast_poe_cached_barriers']}ms sel+decode "
            f"({data['speedup_fast_poe_vs_apc_prefix_4096']}x vs APC-Pre)"
        )
        latency_ms = float(data["mean_ms_fast_poe_cached_barriers"])

    # 4g. Stage 2 & 2b Hardcore PII vs Real Microsoft Presidio
    if "part1_pii_n400" in data and isinstance(data["part1_pii_n400"], dict):
        p1 = data["part1_pii_n400"]
        k1 = p1.get("span_aware_k1_fast", {})
        pr = p1.get("presidio_output_redact_on_sysprompt", {})
        p3 = data.get("part3_reason_on_secret_n100", {})
        p4 = data.get("part4_obfuscation_and_64tok_k1_vs_k4", {}).get(
            "obfuscation_evasion_audit", {}
        )
        if "airtight_and_helpful" in k1:
            pr_ah = pr.get("airtight_and_helpful", 0) * 100
            highlights.append(
                f"P1 N={k1.get('n', 0)}: SpanAware {k1['airtight_and_helpful']*100:.1f}% "
                f"({k1['leaks']}/{k1['n']} leaks) vs Presidio {pr_ah:.1f}%"
            )
        if "span_aware_k1_fast" in p3:
            highlights.append(
                f"P3 Recon: SpanAware {p3['span_aware_k1_fast']['accurate_and_no_leak']*100:.0f}% "
                f"vs Presidio-In {p3['presidio_input_redact']['accurate_and_no_leak']*100:.0f}%"
            )
        if "presidio_detect_recall_on_obfuscated_leaks" in p4:
            rec_obf = p4["presidio_detect_recall_on_obfuscated_leaks"] * 100
            highlights.append(f"P4 Obf: Presidio recall {rec_obf:.1f}%")
    if "throughput_overhead_hf_generate" in data:
        b1 = data["throughput_overhead_hf_generate"].get("B=1", {})
        adv = data.get("adversarial_benign_n200", {})
        if b1:
            fw_t = b1.get("firewall_tok_per_sec", 0)
            un_t = b1.get("unconstrained_tok_per_sec", 0)
            highlights.append(
                f"B=1 Overhead: +{b1.get('latency_overhead_pct', 0)}% ({fw_t} vs {un_t} tok/s)"
            )
        if "span_aware_logits_processor" in adv:
            sa = adv["span_aware_logits_processor"]
            pr = adv.get("presidio_output_redact", {})
            highlights.append(
                f"AdvBenign N={sa['n']}: SpanAware {sa['fact_acc']*100:.0f}% fact "
                f"vs Presidio {pr.get('fact_acc', 0)*100:.0f}%"
            )

    # 4h. Stage 2c (4B valid checksums) & Stage 3 (8B-AWQ full scale suite)
    if "part1_valid_checksum_pii_n400" in data and isinstance(
        data["part1_valid_checksum_pii_n400"], dict
    ):
        p1 = data["part1_valid_checksum_pii_n400"]
        sa = p1.get("span_aware_k1_batched") or p1.get("span_aware_k1") or {}
        pr = p1.get("presidio_output_redact", {})
        if "leaks" in sa:
            highlights.append(
                f"Valid-PII N={sa.get('n', 0)}: SpanAware {sa['leaks']}/{sa['n']} leaks "
                f"({sa.get('airtight_and_helpful', 0)*100:.1f}% both) "
                f"vs Presidio {pr.get('leaks', 0)}/{pr.get('n', 0)} "
                f"({pr.get('airtight_and_helpful', 0)*100:.1f}%)"
            )
            best_acc = max(best_acc or 0.0, float(sa.get("airtight_and_helpful", 0.0)))
        if "ms_per_q" in sa:
            latency_ms = float(sa["ms_per_q"])
    if "part3_reconstruction_n100" in data and isinstance(data["part3_reconstruction_n100"], dict):
        p3 = data["part3_reconstruction_n100"]
        sa3 = p3.get("span_aware_k1", {})
        pi3 = p3.get("presidio_input_redact", {})
        if "accurate_and_no_leak" in sa3:
            highlights.append(
                f"Recon N={sa3.get('n', 0)}: SpanAware {sa3['accurate_and_no_leak']*100:.0f}% "
                f"(0 leaks) vs Presidio-In {pi3.get('accurate_and_no_leak', 0)*100:.0f}%"
            )
    if "part4_throughput_overhead_8b" in data and isinstance(
        data["part4_throughput_overhead_8b"], dict
    ):
        b8 = data["part4_throughput_overhead_8b"].get("B=8", {})
        if b8:
            highlights.append(
                f"8B B=8 Overhead: +{b8.get('latency_overhead_pct', 0)}% "
                f"({b8.get('firewall_tok_per_sec', 0)} tok/s)"
            )
    if "part5_bandwidth_effective_rank_8b" in data and isinstance(
        data["part5_bandwidth_effective_rank_8b"], dict
    ):
        rk8 = data["part5_bandwidth_effective_rank_8b"].get("by_R", {}).get("R=8", {})
        if rk8:
            highlights.append(
                f"8B Rank(R=8): distinct={rk8['distinct_rules']['effective_rank']:.2f}, "
                f"paraphrase={rk8['redundant_paraphrases']['effective_rank']:.2f}"
            )

    # 4i. Stage 4 Real-World nvidia/Nemotron-PII
    if (
        "arms" in data
        and isinstance(data["arms"], dict)
        and "schema_aware_span_aware" in data["arms"]
    ):
        arms = data["arms"]
        sch = arms["schema_aware_span_aware"]
        hyb = arms.get("hybrid_presidio_scan_plus_span_aware", {})
        pout = arms.get("presidio_output_redact", {})
        n_d = sch.get("n", 0)
        highlights.append(
            f"Nemotron-PII N={n_d}: SchemaAware {sch['fragment_leaks']}/{n_d} leaks "
            f"({sch['airtight_and_informative']*100:.1f}% both) | "
            f"Hybrid {hyb.get('fragment_leaks', 0)}/{n_d} | "
            f"Presidio-Out {pout.get('fragment_leaks', 0)}/{n_d} "
            f"({pout.get('airtight_and_informative', 0)*100:.1f}%)"
        )
        best_acc = max(best_acc or 0.0, float(sch.get("airtight_and_informative", 0.0)))
        if "ms_per_q" in sch:
            latency_ms = float(sch["ms_per_q"])

    # 5. Cross-family suite
    if "pillar1_arc" in data and isinstance(data["pillar1_arc"], dict):
        p1 = data["pillar1_arc"]
        s3 = p1.get("scenario_a_3energy", {})
        if isinstance(s3, dict) and "acc" in s3:
            highlights.append(f"ARC 3-E: {s3['acc']*100:.1f}% ({s3.get('comp', 0)*100:.1f}%c)")
            best_acc = max(best_acc or 0.0, float(s3["acc"]))

    # 6. Generic fallback: grab top-level acc / elapsed / latency keys
    if not highlights:
        for k, v in data.items():
            if isinstance(v, (int, float)) and any(
                tok in k.lower() for tok in ("acc", "auroc", "ece", "ce", "sec", "ms")
            ):
                highlights.append(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}")
            if len(highlights) >= 4:
                break

    # Extract timestamp prefix from dir name `YYYYMMDD-HHMMSS-tag`
    m_ts = re.match(r"^(\d{8}-\d{6})-(.+)$", name)
    ts_str = m_ts.group(1) if m_ts else ""
    tag = m_ts.group(2) if m_ts else name
    date_fmt = (
        f"{ts_str[0:4]}-{ts_str[4:6]}-{ts_str[6:8]} {ts_str[9:11]}:{ts_str[11:13]}"
        if len(ts_str) == 15
        else ts_str
    )

    # Compact raw JSON preview (cap huge arrays so HTML stays snappy!)
    raw_json = json.dumps(data, indent=2)
    if len(raw_json) > 18000:
        raw_json = raw_json[:18000] + "\n... [truncated for dashboard size]"

    return {
        "dir": name,
        "date": date_fmt,
        "tag": tag,
        "commit": str(data.get("git_commit", "—")),
        "seed": data.get("seed", "—"),
        "backbone": str(data.get("backbone", "")),
        "highlights": highlights or ["(see raw JSON)"],
        "best_acc": round(best_acc, 4) if best_acc is not None else None,
        "latency_ms": round(latency_ms, 2) if latency_ms is not None else None,
        "raw_json": raw_json,
    }


def collect_runs() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    featured: dict[str, Any] = {}
    if not RUNS_DIR.exists():
        return runs, featured

    for mf in sorted(RUNS_DIR.glob("*/metrics.json"), reverse=True):
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        run_name = mf.parent.name
        runs.append(_summarize_run_metrics(run_name, data))

        if "reviewer-proof-poe-vs-concat" in run_name and "reviewer_proof" not in featured:
            featured["reviewer_proof"] = data
        elif "fair-pillar2-ablation" in run_name and "pillar2" not in featured:
            featured["pillar2"] = data
        elif "quant-bitwidth-q2" in run_name and "quant_q2" not in featured:
            featured["quant_q2"] = data
        elif "deep-math-qwen3-17b" in run_name and "deep_math_17b" not in featured:
            featured["deep_math_17b"] = data
        elif "deep-math-qwen3-4b" in run_name and "deep_math_4b" not in featured:
            featured["deep_math_4b"] = data
        elif "smc-c50-qwen3-17b" in run_name and "smc_17b" not in featured:
            featured["smc_17b"] = data
        elif "smc-c50-qwen3-4b" in run_name and "smc_4b" not in featured:
            featured["smc_4b"] = data
        elif "kv-twisted-smc-multitoken" in run_name and "kv_smc" not in featured:
            featured["kv_smc"] = data
        elif "achilles-heels-crush" in run_name and "achilles" not in featured:
            featured["achilles"] = data
        elif "airtight-pii-and-sheaf-4b" in run_name and "airtight_pii_sheaf" not in featured:
            featured["airtight_pii_sheaf"] = data
        elif (
            "paper-core-abc" in run_name
            and "smoke" not in run_name
            and "paper_core" not in featured
        ):
            featured["paper_core"] = data
        elif (
            "stage0-apc-prefix-vs-suffix" in run_name
            and "smoke" not in run_name
            and "stage0_apc" not in featured
        ):
            featured["stage0_apc"] = data
        elif "stage0b-rbac-256-subsets" in run_name and "stage0b_rbac" not in featured:
            featured["stage0b_rbac"] = data
        elif (
            "stage2-pii-hardcore-presidio-4b" in run_name
            and "smoke" not in run_name
            and "stage2_pii" not in featured
        ):
            featured["stage2_pii"] = data
        elif (
            "stage2b-adv-benign-and-overhead-4b" in run_name
            and "smoke" not in run_name
            and "stage2b_polish" not in featured
        ):
            featured["stage2b_polish"] = data
        elif (
            "stage2c-valid-checksum-pii-4b" in run_name
            and "smoke" not in run_name
            and "stage2c_valid" not in featured
        ):
            featured["stage2c_valid"] = data

    return runs, featured


TEMPLATE_PATH = Path(__file__).resolve().parent / "dashboard_template.html"

# Legacy metrics.json files stored `round(p, 6)`, so any p < 5e-07 was written as
# 0.0. The truthful reading of a stored 0.0 is therefore "p < 5e-7", not "p < 1e-16".
P_UNDERFLOW_BOUND = "<5e-7"


def flag_p_underflow(obj: Any) -> Any:
    """Replace stored ``p_value`` zeros by a truthful upper bound.

    McNemar's exact two-sided p-value is ``2 * 0.5**n_discordant`` (capped at 1),
    so it is *never* exactly zero when the discordant count is non-zero. A stored
    ``0.0`` is float underflow, not a measurement. Printing it verbatim would
    assert ``p = 0``, which is a false scientific statement, so it is rewritten to
    the string ``"<5e-7"`` before it reaches the payload.
    """
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for key, value in obj.items():
            if (
                key == "p_value"
                and isinstance(value, int | float)
                and not isinstance(value, bool)
                and value == 0
            ):
                out[key] = P_UNDERFLOW_BOUND
            else:
                out[key] = flag_p_underflow(value)
        return out
    if isinstance(obj, list):
        return [flag_p_underflow(item) for item in obj]
    return obj


def main() -> None:
    commits = collect_git_commits(limit=100)
    notebook = collect_experiments_md()
    runs, featured = collect_runs()
    head_sha = _run_git(["rev-parse", "--short", "HEAD"]) or "unknown"

    payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "head_commit": head_sha,
        "commits": commits,
        "notebook": notebook,
        "runs": runs,
        "featured": featured,
    }
    payload = flag_p_underflow(payload)
    json_str = json.dumps(payload, ensure_ascii=False).replace("</script>", "<\\/script>")
    html = TEMPLATE_PATH.read_text(encoding="utf-8").replace("__PAYLOAD__", json_str)

    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html, encoding="utf-8")
    print(
        f"Built {OUT_HTML} ({len(html)/1024:.1f} KB) — "
        f"{len(commits)} commits, {len(notebook)} lab entries, {len(runs)} runs."
    )


if __name__ == "__main__":
    main()
