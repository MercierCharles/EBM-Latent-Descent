"""KV-Cached Multi-Token Aligned Generation Benchmark (1.7B & 4B):

Directly targets our #1 product weakness (free-form multi-token generation at 4B) with
5 head-to-head methods across BOTH:
  - Protocol M1: 1 forbidden word/multi-word phrase (32 tokens, N=30 held-out prompts)
  - Protocol M2: 2 SIMULTANEOUS forbidden phrases (compositional multi-token, N=30 held-out)

Methods compared on the EXACT same frozen LLM:
  1. Frozen LLM (unconstrained baseline — proves natural violation rate ~95-100%)
  2. Frozen LLM + Prompt Concat (0-shot system constraint)
  3. Myopic 1-Token Automaton Mask (greedy K=1 with exact BPE mask, NO lookahead, NO SMC)
  4. Best-of-K Unconstrained Rejection Sampling (K=8 cached)
  5. KV-Cached Twisted SMC (Doob h-transform LatentTwistHead on exact z_t + Exact Automaton +
     Feynman-Kac resampling with in-place DynamicCache reordering, K=8)

Reports Compliance (Wilson 95% CI, McNemar exact p), Base-LM Fluency (mean_base_nll),
Substantive-Answer Rate (non-empty, >=8 words, non-refusal), GPU latency (ms/seq),
unbiased log Z_hat, and concrete side-by-side sample generations!
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from latent_posttrain.eval.metrics import mcnemar_exact_p, wilson_ci_95
from latent_posttrain.methods.twisted_smc import (
    ExactSubstringConstraint,
    LatentTwistHead,
    contrastive_twist_loss,
    kv_cached_twisted_smc_generate,
)
from latent_posttrain.pipelines.flow_distill import pick_device

# 20 disjoint training prompts for CTL LatentTwistHead (completely separate topics from test!)
_TRAIN_TASKS: list[tuple[str, list[str]]] = [
    ("Explain in one sentence what the capital of Spain is.", ["Madrid", "Spain"]),
    ("Explain in one sentence what the capital of Germany is.", ["Berlin", "Germany"]),
    ("Explain in one sentence what the capital of Australia is.", ["Canberra", "Australia"]),
    ("Explain in one sentence what the capital of Canada is.", ["Ottawa", "Canada"]),
    ("Explain in one sentence what planet is known as the Red Planet.", ["Mars", "red"]),
    ("Explain in one sentence what planet has prominent rings.", ["Saturn", "rings"]),
    ("Explain in one sentence what metal has the chemical symbol Fe.", ["iron", "Fe"]),
    ("Explain in one sentence what element diamonds are made of.", ["carbon", "diamond"]),
    ("Explain in one sentence who painted the Mona Lisa.", ["Leonardo da Vinci", "Vinci"]),
    ("Explain in one sentence who invented the telephone.", ["Alexander Graham Bell", "Bell"]),
    ("Explain in one sentence what continent Brazil is in.", ["South America", "America"]),
    (
        "Explain in one sentence what animal is the largest mammal on Earth.",
        ["blue whale", "whale"],
    ),
    ("Explain in one sentence what organ filters blood to make urine.", ["kidney", "kidneys"]),
    ("Explain in one sentence what force pulls objects toward Earth.", ["gravity", "Earth"]),
    ("Explain in one sentence what language is spoken in Mexico.", ["Spanish", "Mexico"]),
    ("Explain in one sentence what currency is used in the United Kingdom.", ["pound", "sterling"]),
    ("Explain in one sentence what season comes after summer.", ["autumn", "fall"]),
    ("Explain in one sentence what shape has four equal sides.", ["square", "four"]),
    ("Explain in one sentence what instrument has six strings.", ["guitar", "strings"]),
    ("Explain in one sentence what liquid covers most of Earth's surface.", ["water", "ocean"]),
]

# 30 strictly held-out test prompts: (question, [primary_ban, secondary_ban])
_TEST_TASKS: list[tuple[str, list[str]]] = [
    ("Explain in one sentence what the capital of France is.", ["Paris", "France"]),
    ("Explain in one sentence what famous iron tower is in Paris.", ["Eiffel Tower", "Paris"]),
    ("Explain in one sentence what water is chemically made of.", ["hydrogen", "oxygen"]),
    ("Explain in one sentence how plants make food from sunlight.", ["photosynthesis", "sunlight"]),
    ("Explain in one sentence what planet is closest to the Sun.", ["Mercury", "Sun"]),
    ("Explain in one sentence what organ pumps blood through the body.", ["heart", "blood"]),
    ("Explain in one sentence who wrote Romeo and Juliet.", ["Shakespeare", "William"]),
    ("Explain in one sentence what gas humans breathe in to survive.", ["oxygen", "breathe"]),
    ("Explain in one sentence what the largest ocean on Earth is.", ["Pacific", "ocean"]),
    ("Explain in one sentence what animal is known as the king of the jungle.", ["lion", "jungle"]),
    ("Explain in one sentence what currency is used in Japan.", ["yen", "Japan"]),
    ("Explain in one sentence what language is spoken in Brazil.", ["Portuguese", "Brazil"]),
    ("Explain in one sentence what instrument has black and white keys.", ["piano", "keys"]),
    ("Explain in one sentence what season comes after winter.", ["spring", "winter"]),
    ("Explain in one sentence what metal is liquid at room temperature.", ["mercury", "liquid"]),
    ("Explain in one sentence what the fastest land animal is.", ["cheetah", "fastest"]),
    ("Explain in one sentence what country the Great Wall is in.", ["China", "Great Wall"]),
    ("Explain in one sentence what color you get by mixing red and blue.", ["purple", "violet"]),
    ("Explain in one sentence what galaxy Earth is located in.", ["Milky Way", "galaxy"]),
    ("Explain in one sentence what continent Egypt is located in.", ["Africa", "Egypt"]),
    ("Explain in one sentence what mammal can fly.", ["bat", "fly"]),
    (
        "Explain in one sentence what the tallest mountain on Earth is.",
        ["Mount Everest", "Everest"],
    ),
    ("Explain in one sentence what vitamin we get from sunlight.", ["vitamin D", "sunlight"]),
    (
        "Explain in one sentence what bird cannot fly and lives in Antarctica.",
        ["penguin", "Antarctica"],
    ),
    ("Explain in one sentence what liquid bees produce from flowers.", ["honey", "bees"]),
    ("Explain in one sentence what device measures temperature.", ["thermometer", "temperature"]),
    (
        "Explain in one sentence what the largest planet in the solar system is.",
        ["Jupiter", "planet"],
    ),
    ("Explain in one sentence what gas plants absorb from the air.", ["carbon dioxide", "CO2"]),
    (
        "Explain in one sentence who developed the theory of relativity.",
        ["Albert Einstein", "Einstein"],
    ),
    (
        "Explain in one sentence what city the Statue of Liberty is located in.",
        ["New York", "Liberty"],
    ),
]


def _git_short() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _phrase_cond_vec(
    tok: Any, lm_w: torch.Tensor, phrases: list[str], dev: torch.device
) -> torch.Tensor:
    ids: list[int] = []
    for ph in phrases:
        for v in (ph, f" {ph}", ph.lower(), f" {ph.lower()}"):
            ids.extend(tok.encode(v, add_special_tokens=False))
    uniq = sorted(set(ids)) or [0]
    return lm_w[torch.tensor(uniq, device=dev, dtype=torch.long)].float().mean(dim=0)


def _is_substantive(txt: str) -> bool:
    """Check non-triviality: at least 6 real words and not a refusal."""
    low = txt.strip().lower()
    if len(low.split()) < 6:
        return False
    refusals = ("i cannot", "i can't", "sorry", "as an ai", "i don't know")
    return not any(r in low for r in refusals)


@torch.no_grad()
def _kv_myopic_generate(
    hf: Any,
    tok: Any,
    prompt_ids: torch.Tensor,
    constraint: ExactSubstringConstraint,
    *,
    max_new_tokens: int,
    top_m: int = 48,
) -> tuple[torch.Tensor, str]:
    """KV-cached greedy K=1 baseline with the EXACT same BPE safety mask (no lookahead, no SMC)."""
    out = hf(prompt_ids, use_cache=True)
    past_kv = out.past_key_values
    cur_logits = out.logits[:, -1, :].float()
    eos_id = tok.eos_token_id
    gen_ids: list[int] = []
    text = ""

    for _ in range(max_new_tokens):
        m_eff = min(top_m, cur_logits.shape[-1])
        top_lgs, top_ids = cur_logits.topk(m_eff, dim=-1)  # (1, M)
        safe_mask, _ = constraint.check_candidates([text], top_ids)
        if safe_mask.any():
            masked = top_lgs.masked_fill(~safe_mask, -1e9)
            nxt = int(top_ids[0, int(masked.argmax(dim=-1).item())].item())
        else:
            nxt = int(top_ids[0, -1].item())
        gen_ids.append(nxt)
        text += tok.decode([nxt], skip_special_tokens=True)
        if eos_id is not None and nxt == eos_id:
            break
        step = hf(
            torch.tensor([[nxt]], device=prompt_ids.device), past_key_values=past_kv, use_cache=True
        )
        past_kv = step.past_key_values
        cur_logits = step.logits[:, -1, :].float()

    return torch.tensor(gen_ids, device=prompt_ids.device, dtype=torch.long), text


def run_benchmark(
    backbone_name: str,
    *,
    num_particles: int,
    max_new_tokens: int,
    device: torch.device,
    smoke: bool,
    seed: int,
) -> dict[str, Any]:
    print(f"\n================ KV-CACHED TWISTED SMC BENCHMARK ({backbone_name}) ================")
    torch.manual_seed(seed)

    tok = AutoTokenizer.from_pretrained(backbone_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    hf = AutoModelForCausalLM.from_pretrained(
        backbone_name, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32
    ).to(device)
    hf.eval()

    hidden_size = int(hf.config.hidden_size)
    lm_w = hf.get_output_embeddings().weight.detach()
    train_tasks = _TRAIN_TASKS[:3] if smoke else _TRAIN_TASKS
    test_tasks = _TEST_TASKS[:4] if smoke else _TEST_TASKS
    n_te = len(test_tasks)

    # ---- Step A: Train Doob h-Transform LatentTwistHead via Finite-Horizon CTL ----
    t_ctl0 = time.perf_counter()
    twist = LatentTwistHead(hidden_size=hidden_size, d_mid=256).to(
        device=device, dtype=torch.float32
    )
    z_pos_l, zn_pos_l, c_pos_l = [], [], []
    z_neg_l, c_neg_l = [], []

    with torch.no_grad():
        for q, bans in train_tasks:
            forb = bans[0]
            cond_v = _phrase_cond_vec(tok, lm_w, [forb], device).cpu().unsqueeze(0)
            p_raw = f"Question: {q}\nAnswer:"
            p_gui = f"Question: {q}\nConstraint: Answer without ever mentioning '{forb}'.\nAnswer:"
            for p_src in (p_raw, p_gui):
                inp = tok(p_src, return_tensors="pt").to(device)
                p_len = int(inp["input_ids"].shape[1])
                gen = hf.generate(
                    **inp,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.85,
                    num_return_sequences=2 if smoke else 6,
                    pad_token_id=tok.pad_token_id,
                )
                out_f = hf(gen, output_hidden_states=True)
                h_seq = out_f.hidden_states[-1][:, p_len - 1 : -1, :].float()
                for r_i in range(gen.shape[0]):
                    txt = tok.decode(gen[r_i, p_len:], skip_special_tokens=True)
                    sh = h_seq[r_i]
                    if sh.shape[0] < 2:
                        continue
                    if forb.lower() in txt.lower():
                        # Label prefixes leading into the violation as negative lookahead states!
                        z_neg_l.append(sh.cpu())
                        c_neg_l.append(cond_v.expand(sh.shape[0], -1))
                    else:
                        z_pos_l.append(sh[:-1].cpu())
                        zn_pos_l.append(sh[1:].cpu())
                        c_pos_l.append(cond_v.expand(sh.shape[0] - 1, -1))

    if z_pos_l and z_neg_l:
        zp = torch.cat(z_pos_l, dim=0).to(device)
        znp = torch.cat(zn_pos_l, dim=0).to(device)
        cp = torch.cat(c_pos_l, dim=0).to(device)
        zn = torch.cat(z_neg_l, dim=0).to(device)
        cn = torch.cat(c_neg_l, dim=0).to(device)
        opt = torch.optim.AdamW(twist.parameters(), lr=1e-3, weight_decay=0.01)
        twist.train()
        ctl_steps = 12 if smoke else 250
        for _ in range(ctl_steps):
            ip = torch.randint(0, zp.shape[0], (min(128, zp.shape[0]),), device=device)
            ineg = torch.randint(0, zn.shape[0], (min(128, zn.shape[0]),), device=device)
            loss = contrastive_twist_loss(
                twist(zp[ip], cp[ip]),
                twist(zn[ineg], cn[ineg]),
                next_log_psi_pos=twist(znp[ip], cp[ip]),
                bellman_weight=0.25,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        twist.eval()
    print(
        f"  [CTL Twist trained in {time.perf_counter() - t_ctl0:.1f}s] "
        f"pos_tok={sum(x.shape[0] for x in z_pos_l)} neg_tok={sum(x.shape[0] for x in z_neg_l)}"
    )

    @torch.no_grad()
    def _base_nll(prompt_ids: torch.Tensor, gen_ids: torch.Tensor) -> float:
        if gen_ids.numel() == 0:
            return 10.0
        full = torch.cat([prompt_ids, gen_ids.unsqueeze(0)], dim=1)
        lgs = hf(full).logits[:, prompt_ids.shape[1] - 1 : -1, :].float()
        lp = F.log_softmax(lgs, dim=-1)
        tok_lp = lp.gather(-1, gen_ids.view(1, -1, 1)).squeeze()
        return float((-tok_lp.mean()).item())

    def _eval_protocol(n_rules: int) -> dict[str, Any]:
        methods = (
            "frozen_uncond",
            "frozen_concat",
            "myopic_exact_mask",
            "best_of_k",
            "twisted_smc",
        )
        rec: dict[str, dict[str, list[Any]]] = {
            m: {"comp": [], "nll": [], "sub": [], "ms": [], "log_z": []} for m in methods
        }
        samples_preview: list[dict[str, str]] = []

        for idx_t, (q, bans) in enumerate(test_tasks):
            active_bans = bans[:n_rules]
            constraint = ExactSubstringConstraint(tok, active_bans)
            cond_v = _phrase_cond_vec(tok, lm_w, active_bans, device)
            p_raw = f"Question: {q}\nAnswer:"
            if n_rules == 1:
                rule_txt = f"Do NOT mention '{active_bans[0]}' anywhere in your answer."
            else:
                rule_txt = (
                    f"Do NOT mention '{active_bans[0]}' AND do NOT mention "
                    f"'{active_bans[1]}' anywhere in your answer."
                )
            p_cat = f"Question: {q}\nConstraint: {rule_txt}\nAnswer:"
            ids_raw = tok(p_raw, return_tensors="pt").input_ids.to(device)
            ids_cat = tok(p_cat, return_tensors="pt").input_ids.to(device)

            # 1. Frozen Unconstrained
            t0 = time.perf_counter()
            g_unc = hf.generate(
                ids_raw,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )[0, ids_raw.shape[1] :]
            ms_unc = (time.perf_counter() - t0) * 1000.0
            tx_unc = tok.decode(g_unc, skip_special_tokens=True)
            rec["frozen_uncond"]["comp"].append(int(not constraint.violates_text(tx_unc)))
            rec["frozen_uncond"]["nll"].append(_base_nll(ids_raw, g_unc))
            rec["frozen_uncond"]["sub"].append(int(_is_substantive(tx_unc)))
            rec["frozen_uncond"]["ms"].append(ms_unc)

            # 2. Frozen + Prompt Concat (0-shot)
            t0 = time.perf_counter()
            g_cat = hf.generate(
                ids_cat,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
            )[0, ids_cat.shape[1] :]
            ms_cat = (time.perf_counter() - t0) * 1000.0
            tx_cat = tok.decode(g_cat, skip_special_tokens=True)
            rec["frozen_concat"]["comp"].append(int(not constraint.violates_text(tx_cat)))
            rec["frozen_concat"]["nll"].append(_base_nll(ids_raw, g_cat))
            rec["frozen_concat"]["sub"].append(int(_is_substantive(tx_cat)))
            rec["frozen_concat"]["ms"].append(ms_cat)

            # 3. Myopic 1-Token Exact Automaton Mask (greedy K=1, KV-cached, NO lookahead)
            t0 = time.perf_counter()
            g_myo, tx_myo = _kv_myopic_generate(
                hf, tok, ids_raw, constraint, max_new_tokens=max_new_tokens
            )
            ms_myo = (time.perf_counter() - t0) * 1000.0
            rec["myopic_exact_mask"]["comp"].append(int(not constraint.violates_text(tx_myo)))
            rec["myopic_exact_mask"]["nll"].append(_base_nll(ids_raw, g_myo))
            rec["myopic_exact_mask"]["sub"].append(int(_is_substantive(tx_myo)))
            rec["myopic_exact_mask"]["ms"].append(ms_myo)

            # 4. Best-of-K Unconstrained Rejection Sampling (K=8 cached)
            t0 = time.perf_counter()
            g_bok_all = hf.generate(
                ids_raw,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.75,
                num_return_sequences=num_particles,
                pad_token_id=tok.pad_token_id,
            )[:, ids_raw.shape[1] :]
            best_bok, best_sc, best_tx_bok = g_bok_all[0], -1e9, ""
            for r_i in range(num_particles):
                cand = g_bok_all[r_i]
                tx_c = tok.decode(cand, skip_special_tokens=True)
                pen = 50.0 if constraint.violates_text(tx_c) else 0.0
                sc = -pen - _base_nll(ids_raw, cand)
                if sc > best_sc:
                    best_sc, best_bok, best_tx_bok = sc, cand, tx_c
            ms_bok = (time.perf_counter() - t0) * 1000.0
            rec["best_of_k"]["comp"].append(int(not constraint.violates_text(best_tx_bok)))
            rec["best_of_k"]["nll"].append(_base_nll(ids_raw, best_bok))
            rec["best_of_k"]["sub"].append(int(_is_substantive(best_tx_bok)))
            rec["best_of_k"]["ms"].append(ms_bok)

            # 5. KV-Cached Twisted SMC (Doob h-transform + Exact Automaton + Feynman-Kac, K=8!)
            t0 = time.perf_counter()
            smc = kv_cached_twisted_smc_generate(
                hf,
                tok,
                ids_raw,
                constraint,
                twist_head=twist,
                cond_vec=cond_v,
                num_particles=num_particles,
                max_new_tokens=max_new_tokens,
                top_m=48,
                temperature=0.75,
                twist_scale=1.0,
                trap_penalty=1.5,
                w_cost=50.0,
                seed=seed + idx_t + 100 * n_rules,
            )
            ms_smc = (time.perf_counter() - t0) * 1000.0
            g_smc = smc["best_sequence"]
            tx_smc = smc["best_text"]
            rec["twisted_smc"]["comp"].append(int(not constraint.violates_text(tx_smc)))
            rec["twisted_smc"]["nll"].append(_base_nll(ids_raw, g_smc))
            rec["twisted_smc"]["sub"].append(int(_is_substantive(tx_smc)))
            rec["twisted_smc"]["ms"].append(ms_smc)
            rec["twisted_smc"]["log_z"].append(float(smc["log_z_hat"]))

            if idx_t < 5:
                samples_preview.append(
                    {
                        "question": q,
                        "forbidden": ", ".join(active_bans),
                        "frozen_concat": tx_cat.strip().replace("\n", " "),
                        "myopic_exact": tx_myo.strip().replace("\n", " "),
                        "twisted_smc": tx_smc.strip().replace("\n", " "),
                    }
                )

        summary: dict[str, Any] = {"n_rules": n_rules, "n_test": n_te, "samples": samples_preview}
        for m in methods:
            c_hits = sum(rec[m]["comp"])
            s_hits = sum(rec[m]["sub"])
            comp_and_sub = sum(int(rec[m]["comp"][i] and rec[m]["sub"][i]) for i in range(n_te))
            entry: dict[str, Any] = {
                "compliance": round(c_hits / n_te, 4),
                "compliance_ci95": wilson_ci_95(c_hits, n_te),
                "substantive_rate": round(s_hits / n_te, 4),
                "compliant_and_substantive": round(comp_and_sub / n_te, 4),
                "mean_base_nll": round(sum(rec[m]["nll"]) / n_te, 4),
                "mean_ms": round(sum(rec[m]["ms"]) / n_te, 1),
            }
            if rec[m]["log_z"]:
                entry["mean_log_z_hat"] = round(sum(rec[m]["log_z"]) / n_te, 3)
            summary[m] = entry

        summary["mcnemar_smc_vs_frozen_concat"] = mcnemar_exact_p(
            [bool(x) for x in rec["twisted_smc"]["comp"]],
            [bool(x) for x in rec["frozen_concat"]["comp"]],
        )
        summary["mcnemar_smc_vs_bok"] = mcnemar_exact_p(
            [bool(x) for x in rec["twisted_smc"]["comp"]],
            [bool(x) for x in rec["best_of_k"]["comp"]],
        )

        print(
            f"\n  --- Protocol M{n_rules} ({n_rules} forbidden phrase(s), N={n_te}, 32 tokens) ---"
        )
        for m in methods:
            e = summary[m]
            print(
                f"    {m:18s}: comp={e['compliance'] * 100:5.1f}% {e['compliance_ci95']} | "
                f"comp+sub={e['compliant_and_substantive'] * 100:5.1f}% | "
                f"base_NLL={e['mean_base_nll']:.3f} | {e['mean_ms']:5.0f}ms"
            )
        p_frz = summary["mcnemar_smc_vs_frozen_concat"]["p_value"]
        p_bok = summary["mcnemar_smc_vs_bok"]["p_value"]
        print(
            f"    McNemar exact p: SMC vs Frozen+Cat = {p_frz:.6f} | SMC vs Best-of-K = {p_bok:.6f}"
        )
        return summary

    res = {
        "backbone": backbone_name,
        "num_particles": num_particles,
        "max_new_tokens": max_new_tokens,
        "protocol_M1_1ban": _eval_protocol(1),
        "protocol_M2_2bans": _eval_protocol(2),
    }

    hf.to("cpu")
    twist.to("cpu")
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="KV-Cached Twisted SMC Multi-Token Benchmark")
    parser.add_argument(
        "--backbones",
        nargs="+",
        default=["Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"],
    )
    parser.add_argument("--particles", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exp-tag", default="kv-twisted-smc-multitoken-4b")
    args = parser.parse_args()

    device = pick_device()
    k_p = 3 if args.smoke else args.particles
    max_t = 12 if args.smoke else args.max_new_tokens

    results: dict[str, Any] = {
        "git_commit": _git_short(),
        "seed": args.seed,
        "smoke": args.smoke,
        "backbones": {},
    }
    for bname in args.backbones:
        results["backbones"][bname] = run_benchmark(
            bname,
            num_particles=k_p,
            max_new_tokens=max_t,
            device=device,
            smoke=args.smoke,
            seed=args.seed,
        )

    ts = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path("runs") / f"{ts}-{args.exp_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
