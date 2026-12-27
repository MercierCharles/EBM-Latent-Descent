"""Pretrained Factor-Graph Compositional EBM: Train on D={0,1,2} -> Zero-Shot OOD D=4,6,8!

Unifies our two major findings:
1. Pretrained Qwen3 cloned layers crack 1-hop modular arithmetic to 100% (breaking 2-way parity).
2. Factor-Graph compositional energy E(x, Z, u) with weight-shared local factor E_step breaks
   the 3-way+ parity barrier and propagates information hop-by-hop via K-step gradient descent.

Trains ONLY on D in {0, 1, 2} (zero intermediate labels, zero CoT, zero D=4/6/8 training data),
then evaluates 100% ZERO-SHOT OOD on:
- Exact untouched 512-sample multihop D=4 benchmark (seed=1042)
- OOD multihop D=6 (256 samples)
- OOD multihop D=8 (256 samples)
across K = 0, 1, 2, 4, 6, 8, 12, 16, 24, 32 steps of joint energy gradient descent!
"""

from __future__ import annotations

import argparse
import math
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from run_factor_ebm import _generate_4var_prompts
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import compute_ece, save_run_metrics
from latent_posttrain.methods.ebm_pretrained_factor import PretrainedFactorGraphEBM
from latent_posttrain.pipelines.common import decode_from_core_seq, encode_prompts_left_padded
from latent_posttrain.pipelines.flow_distill import pick_device
from latent_posttrain.tasks.multihop import generate_multihop_dataset


@torch.no_grad()
def _encode_unique_clauses_l22(
    backbone: SplitBackbone,
    tokenizer: Any,
    clause_texts: list[str],
    *,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Run frozen Prelude+Core ONCE per unique clause -> `(U, max_L, D)` bf16 + mask."""
    unique: list[str] = []
    str2idx: dict[str, int] = {}
    for txt in clause_texts:
        if txt not in str2idx:
            str2idx[txt] = len(unique)
            unique.append(txt)

    pad_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
    tok_seqs = [tokenizer.encode(t, add_special_tokens=False) for t in unique]
    max_l = max(len(s) for s in tok_seqs)

    h_out = torch.zeros((len(unique), max_l, backbone.hidden_size), dtype=torch.bfloat16)
    m_out = torch.zeros((len(unique), max_l), dtype=torch.bool)

    for start in range(0, len(unique), batch_size):
        end = min(start + batch_size, len(unique))
        bsz = end - start
        ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((bsz, max_l), dtype=torch.long)
        for i, seq in enumerate(tok_seqs[start:end]):
            # Left-pad so causal RoPE aligns cleanly to real tokens.
            offset = max_l - len(seq)
            ids[i, offset:] = torch.tensor(seq, dtype=torch.long)
            mask[i, offset:] = 1
        ids_d = ids.to(device)
        mask_d = mask.to(device)
        h_seq = backbone.run_core(
            backbone.run_prelude(ids_d, attention_mask=mask_d), attention_mask=mask_d
        )
        h_out[start:end] = h_seq.to(torch.bfloat16).cpu()
        m_out[start:end] = mask.bool()

    return h_out, m_out, str2idx


@torch.no_grad()
def build_split_data(
    backbone: SplitBackbone,
    tokenizer: Any,
    prompts: list[str],
    answers: list[str],
    depths: list[int],
    *,
    num_lines: int,
    init_map: dict[str, int],
    step_map: dict[str, int],
    query_map: dict[str, int],
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Collect full-prompt Layer-22 `h_seq`, `h0`, `target_ids`, and clause indices."""
    init_idx: list[int] = []
    step_idx: list[list[int]] = []
    query_idx: list[int] = []
    for p in prompts:
        lines = p.splitlines()
        assert len(lines) == num_lines + 2
        init_idx.append(init_map[lines[0]])
        step_idx.append([step_map[lines[1 + t]] for t in range(num_lines)])
        query_idx.append(query_map[lines[-1] + " "])

    h_chunks: list[torch.Tensor] = []
    m_chunks: list[torch.Tensor] = []
    h0_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []
    for start in range(0, len(prompts), batch_size):
        ids, mask, tgts = encode_prompts_left_padded(
            prompts[start : start + batch_size],
            answers[start : start + batch_size],
            backbone=backbone,
            tokenizer=tokenizer,
            max_len=256,
            device=device,
        )
        h_seq = backbone.run_core(
            backbone.run_prelude(ids, attention_mask=mask), attention_mask=mask
        )
        h_chunks.append(h_seq.to(torch.bfloat16).cpu())
        m_chunks.append(mask.cpu())
        h0_list.append(h_seq[:, -1, :].to(torch.bfloat16).cpu())
        tgt_list.append(tgts.cpu())

    max_s = max(c.shape[1] for c in h_chunks)
    h_seq_all = torch.cat([F.pad(c, (0, 0, max_s - c.shape[1], 0)) for c in h_chunks], dim=0)
    mask_all = torch.cat([F.pad(m, (max_s - m.shape[1], 0), value=0) for m in m_chunks], dim=0)

    return {
        "init_idx": torch.tensor(init_idx, dtype=torch.long),
        "step_idx": torch.tensor(step_idx, dtype=torch.long) if num_lines > 0 else None,
        "query_idx": torch.tensor(query_idx, dtype=torch.long),
        "h_seq": h_seq_all,
        "ctx_mask": mask_all.bool(),
        "h0": torch.cat(h0_list, dim=0),
        "target_ids": torch.cat(tgt_list, dim=0),
        "depths": depths,
        "num_lines": num_lines,
    }


def _fetch_clauses(
    split: dict[str, Any],
    idx: torch.Tensor,
    tables: dict[str, tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
]:
    init_h_tab, init_m_tab = tables["init"]
    step_h_tab, step_m_tab = tables["step"]
    q_h_tab, q_m_tab = tables["query"]

    i_idx = split["init_idx"][idx]
    q_idx = split["query_idx"][idx]
    init_h = init_h_tab[i_idx].to(device)
    init_m = init_m_tab[i_idx].to(device)
    q_h = q_h_tab[q_idx].to(device)
    q_m = q_m_tab[q_idx].to(device)

    if split["step_idx"] is not None:
        s_idx = split["step_idx"][idx]  # (B, D)
        step_h = step_h_tab[s_idx].to(device)  # (B, D, L_step, D_llm)
        step_m = step_m_tab[s_idx].to(device)
    else:
        step_h, step_m = None, None
    return init_h, init_m, step_h, step_m, q_h, q_m


@torch.no_grad()
def eval_split(
    backbone: SplitBackbone,
    ebm: PretrainedFactorGraphEBM,
    split: dict[str, Any],
    tables: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    k_grid: list[int],
    step_size_z: float,
    step_size_u: float,
    eps_rel: float,
    device: torch.device,
    batch_size: int = 32,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate BOTH K-step joint energy gradient descent AND equilibrium fixed point."""
    ebm.eval()
    n = int(split["h0"].shape[0])
    depths: list[int] = split["depths"]
    rows: list[dict[str, Any]] = []

    def _decode_and_score(h_all: torch.Tensor) -> tuple[float, float, float, dict[str, float]]:
        confs: list[float] = []
        corrs: list[int] = []
        ces: list[float] = []
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            lg = decode_from_core_seq(
                backbone,
                split["h_seq"][s:e].to(device),
                h_all[s:e].to(device),
                attention_mask=split["ctx_mask"][s:e].to(device),
            ).float()
            tgt_b = split["target_ids"][s:e].to(device)
            ce_v = F.cross_entropy(lg, tgt_b, reduction="none")
            cf_v, pr_v = torch.softmax(lg, dim=-1).max(dim=-1)
            confs.extend(cf_v.cpu().tolist())
            corrs.extend((pr_v == tgt_b).to(torch.int64).cpu().tolist())
            ces.extend(ce_v.cpu().tolist())
        by_d = {}
        for dep in sorted(set(depths)):
            idxs = [i for i, dd in enumerate(depths) if dd == dep]
            by_d[f"d{dep}"] = round(sum(corrs[i] for i in idxs) / len(idxs), 4)
        return (
            round(sum(corrs) / n, 4),
            round(sum(ces) / n, 4),
            round(compute_ece(confs, corrs), 4),
            by_d,
        )

    # 1. Exact equilibrium reference (K -> inf fixed point of E = 0).
    t_eq = time.perf_counter()
    eq_chunks: list[torch.Tensor] = []
    for s in range(0, n, batch_size):
        idx = torch.arange(s, min(s + batch_size, n))
        ih, im, sh, sm, qh, qm = _fetch_clauses(split, idx, tables, device)
        h_eq = ebm.forward_equilibrium(
            backbone, ih, im, sh, sm, qh, qm, split["h0"][idx].to(device), state_noise_std=0.0
        )
        eq_chunks.append(h_eq.cpu())
    eq_acc, eq_ce, eq_ece, eq_by_d = _decode_and_score(torch.cat(eq_chunks, dim=0))
    eq_row = {
        "mode": "equilibrium_inf",
        "acc": eq_acc,
        "ce": eq_ce,
        "ece": eq_ece,
        "latency_ms": round((time.perf_counter() - t_eq) * 1000.0, 1),
        "by_depth": eq_by_d,
    }

    # 2. Genuine K-step simultaneous gradient descent on joint scalar energy E(x, Z, u).
    for k in k_grid:
        t0 = time.perf_counter()
        chunks: list[torch.Tensor] = []
        e_ends: list[float] = []
        for s in range(0, n, batch_size):
            e = min(s + batch_size, n)
            idx = torch.arange(s, e)
            h0_b = split["h0"][idx].to(device)
            if k == 0:
                chunks.append(h0_b.cpu())
                e_ends.append(0.0)
            else:
                ih, im, sh, sm, qh, qm = _fetch_clauses(split, idx, tables, device)
                h_ref, diag = ebm.refine(
                    backbone,
                    ih,
                    im,
                    sh,
                    sm,
                    qh,
                    qm,
                    h0_b,
                    steps=k,
                    step_size_z=step_size_z,
                    step_size_u=step_size_u,
                    epsilon=eps_rel,
                    relative_eps=True,
                )
                chunks.append(h_ref.cpu())
                e_ends.append(diag["ebm_energy_end"] * (e - s))

        acc, ce, ece, by_d = _decode_and_score(torch.cat(chunks, dim=0))
        rows.append(
            {
                "K": k,
                "acc": acc,
                "ce": ce,
                "ece": ece,
                "energy_end": round(sum(e_ends) / n, 5),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "by_depth": by_d,
            }
        )
    return rows, eq_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Pretrained Factor-Graph Compositional EBM")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--step-layers", type=int, default=4)
    parser.add_argument("--read-layers", type=int, default=2)
    parser.add_argument("--phase1-steps", type=int, default=2000)
    parser.add_argument("--phase2-steps", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-lr", type=float, default=1.5e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--step-size-z", type=float, default=0.4)
    parser.add_argument("--step-size-u", type=float, default=0.4)
    parser.add_argument("--eps-rel", type=float, default=1.5)
    parser.add_argument("--k-grid", default="0,1,2,4,8,16")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="pretrained-factor-ebm-ood")
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    b_cfg = BackboneConfig(
        name=args.backbone,
        prelude_layers=args.prelude_layers,
        core_layers=args.core_layers,
        freeze_backbone=True,
    )
    backbone = SplitBackbone.from_config(b_cfg, device=device)
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)

    t0 = time.perf_counter()
    # 1. Generate training prompts ONLY for D in {0, 1, 2} (ZERO D=4, 6, 8 training examples!).
    p0, a0, dep0 = _generate_4var_prompts(6000, num_lines=0, seed=6000)
    p1, a1, dep1 = _generate_4var_prompts(16000, num_lines=1, seed=6001, d0_cap=0.20)
    p2, a2, dep2 = _generate_4var_prompts(16000, num_lines=2, seed=6002, d0_cap=0.10)

    # 2. Exact untouched 512 multihop D=4 benchmark (seed=1042) + OOD D=6 & D=8.
    exs_d4 = generate_multihop_dataset(num_samples=512, difficulty=4, seed=args.seed + 1000)
    p4_ev = [e.prompt for e in exs_d4]
    a4_ev = [e.answer for e in exs_d4]
    dep4_ev = []
    for e in exs_d4:
        lines = e.prompt.splitlines()
        tvar = lines[-1].split("What is ")[1].split("?")[0].strip()
        dmap = {v: 0 for v in ["a", "b", "c", "d"]}
        for line in lines[1:-1]:
            dst, rhs = line.split(" = ")
            src = rhs.split("(")[1].split()[0]
            dmap[dst.strip()] = dmap[src.strip()] + 1
        dep4_ev.append(dmap[tvar])

    p6_ev, a6_ev, dep6_ev = _generate_4var_prompts(256, num_lines=6, seed=9006)
    p8_ev, a8_ev, dep8_ev = _generate_4var_prompts(256, num_lines=8, seed=9008)

    # Encode all unique clauses once at exact Layer 22!
    all_prompts = p0 + p1 + p2 + p4_ev + p6_ev + p8_ev
    all_inits = [p.splitlines()[0] for p in all_prompts]
    all_steps = [line for p in all_prompts for line in p.splitlines()[1:-1]]
    all_queries = [p.splitlines()[-1] + " " for p in all_prompts]

    init_h_tab, init_m_tab, init_map = _encode_unique_clauses_l22(
        backbone, tokenizer, all_inits, device=device
    )
    step_h_tab, step_m_tab, step_map = _encode_unique_clauses_l22(
        backbone, tokenizer, all_steps, device=device
    )
    q_h_tab, q_m_tab, q_map = _encode_unique_clauses_l22(
        backbone, tokenizer, all_queries, device=device
    )
    tables = {
        "init": (init_h_tab, init_m_tab),
        "step": (step_h_tab, step_m_tab),
        "query": (q_h_tab, q_m_tab),
    }
    print(
        f"[clauses] unique init={len(init_map)} step={len(step_map)} query={len(q_map)} "
        f"encoded in {time.perf_counter() - t0:.1f}s"
    )

    tr_splits = {
        0: build_split_data(
            backbone, tokenizer, p0, a0, dep0, num_lines=0,
            init_map=init_map, step_map=step_map, query_map=q_map, device=device,
        ),
        1: build_split_data(
            backbone, tokenizer, p1, a1, dep1, num_lines=1,
            init_map=init_map, step_map=step_map, query_map=q_map, device=device,
        ),
        2: build_split_data(
            backbone, tokenizer, p2, a2, dep2, num_lines=2,
            init_map=init_map, step_map=step_map, query_map=q_map, device=device,
        ),
    }
    ev_d4 = build_split_data(
        backbone, tokenizer, p4_ev, a4_ev, dep4_ev, num_lines=4,
        init_map=init_map, step_map=step_map, query_map=q_map, device=device,
    )
    ev_d6 = build_split_data(
        backbone, tokenizer, p6_ev, a6_ev, dep6_ev, num_lines=6,
        init_map=init_map, step_map=step_map, query_map=q_map, device=device,
    )
    ev_d8 = build_split_data(
        backbone, tokenizer, p8_ev, a8_ev, dep8_ev, num_lines=8,
        init_map=init_map, step_map=step_map, query_map=q_map, device=device,
    )
    print(f"[collect] all splits ready in {time.perf_counter() - t0:.1f}s")

    m_cfg = MethodConfig(
        name="ebm", steps=8, ebm_step_size=args.step_size_u, ebm_epsilon=args.eps_rel
    )
    ebm = PretrainedFactorGraphEBM(
        backbone,
        m_cfg,
        step_layers=args.step_layers,
        read_layers=args.read_layers,
    ).move_to_device(device, block_dtype=torch.bfloat16)
    rms_scale = ebm.set_latent_scale(tr_splits[1]["h0"])
    u_mean_vec = (tr_splits[1]["h0"].float().mean(dim=0, keepdim=True) / rms_scale).to(device)
    n_params = sum(p.numel() for p in ebm.parameters())
    print(
        f"[pretrained-factor-ebm-v2] params={n_params / 1e6:.2f}M native-state "
        f"layers=(step={args.step_layers},read={args.read_layers}) rms={rms_scale:.3f}"
    )

    total_steps = args.phase1_steps + args.phase2_steps
    opt = torch.optim.AdamW(
        ebm.parameter_groups(block_lr=args.block_lr, head_lr=args.head_lr, weight_decay=0.01)
    )
    warmup = 150

    def _lr_mult(step_i: int) -> float:
        if step_i < warmup:
            return float(step_i + 1) / float(warmup)
        prog = (step_i - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    rng = random.Random(args.seed)
    t_tr = time.perf_counter()

    phases = [
        ("P1-D0+D1", args.phase1_steps, [0, 1], [0.25, 0.75]),
        ("P2-D0+D1+D2", args.phase2_steps, [0, 1, 2], [0.10, 0.35, 0.55]),
    ]
    stage_logs: list[dict[str, Any]] = []

    for p_name, n_st, d_choices, d_weights in phases:
        print(f"\n--- {p_name} ({n_st} steps, D={d_choices}, w={d_weights}) ---")
        ebm.train()
        ema_ce = 2.30
        t_p = time.perf_counter()

        for step_i in range(1, n_st + 1):
            d_pick = rng.choices(d_choices, weights=d_weights, k=1)[0]
            tr = tr_splits[d_pick]
            idx = torch.randint(0, int(tr["h0"].shape[0]), (args.batch_size,))
            ih, im, sh, sm, qh, qm = _fetch_clauses(tr, idx, tables, device)
            h0_b = tr["h0"][idx].to(device)
            h_seq_b = tr["h_seq"][idx].to(device)
            mask_b = tr["ctx_mask"][idx].to(device)
            tgt_b = tr["target_ids"][idx].to(device)

            # Force canonical latent state learning via 60% u0 -> u_mean dropout during train.
            u0_real = h0_b.float() / rms_scale
            drop_m = torch.rand((args.batch_size, 1), device=device) < 0.60
            u0_train = torch.where(drop_m, u_mean_vec.expand_as(u0_real), u0_real)

            h_star = ebm.forward_equilibrium(
                backbone,
                ih,
                im,
                sh,
                sm,
                qh,
                qm,
                h0_b,
                state_noise_std=0.05,
                u0_override=u0_train,
            )
            logits = decode_from_core_seq(backbone, h_seq_b, h_star, attention_mask=mask_b)
            loss = F.cross_entropy(logits.float(), tgt_b)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ebm.parameters(), 1.0)
            opt.step()
            sched.step()
            ema_ce = 0.95 * ema_ce + 0.05 * float(loss.detach())

            if step_i % max(200, n_st // 5) == 0 or step_i == n_st:
                print(
                    f"  [{p_name} {step_i:4d}/{n_st} ({time.perf_counter() - t_p:5.1f}s)] "
                    f"ema_ce={ema_ce:.4f} step_ce={float(loss.detach()):.4f} (D={d_pick})"
                )

        # Quick ZERO-SHOT D=4 snapshot (equilibrium + K=16 descent)!
        snap_rows, snap_eq = eval_split(
            backbone,
            ebm,
            ev_d4,
            tables,
            k_grid=[16],
            step_size_z=args.step_size_z,
            step_size_u=args.step_size_u,
            eps_rel=args.eps_rel,
            device=device,
        )
        eq_d = " ".join(f"{k}={v * 100:4.1f}%" for k, v in snap_eq["by_depth"].items())
        k16 = snap_rows[0]
        k16_d = " ".join(f"{k}={v * 100:4.1f}%" for k, v in k16["by_depth"].items())
        print(
            f"  >>> ZERO-SHOT D=4 after {p_name}:\n"
            f"      Equilibrium: acc={snap_eq['acc'] * 100:.2f}% ce={snap_eq['ce']:.4f} | {eq_d}\n"
            f"      Descent K=16: acc={k16['acc'] * 100:.2f}% ce={k16['ce']:.4f} "
            f"E={k16['energy_end']:.5f} | {k16_d}"
        )
        stage_logs.append({"phase": p_name, "d4_eq": snap_eq, "d4_k16": k16})

    k_grid = [int(s) for s in args.k_grid.split(",") if s]
    d4_rows, d4_eq = eval_split(
        backbone, ebm, ev_d4, tables, k_grid=k_grid, step_size_z=args.step_size_z,
        step_size_u=args.step_size_u, eps_rel=args.eps_rel, device=device,
    )
    d6_rows, d6_eq = eval_split(
        backbone, ebm, ev_d6, tables, k_grid=k_grid, step_size_z=args.step_size_z,
        step_size_u=args.step_size_u, eps_rel=args.eps_rel, device=device,
    )
    d8_rows, d8_eq = eval_split(
        backbone, ebm, ev_d8, tables, k_grid=k_grid, step_size_z=args.step_size_z,
        step_size_u=args.step_size_u, eps_rel=args.eps_rel, device=device,
    )

    for title, rows, eq in [
        ("ZERO-SHOT OOD multihop D=4 (512 exact benchmark)", d4_rows, d4_eq),
        ("ZERO-SHOT OOD multihop D=6 (256)", d6_rows, d6_eq),
        ("ZERO-SHOT OOD multihop D=8 (256)", d8_rows, d8_eq),
    ]:
        print(f"\n=== {title} ===")
        eq_d = " ".join(f"{k}={v * 100:4.1f}%" for k, v in eq["by_depth"].items())
        print(
            f"  EQ* | acc={eq['acc'] * 100:5.2f}% ce={eq['ce']:.4f} "
            f"ece={eq['ece']:.4f} ({eq['latency_ms']:5.1f}ms) | {eq_d}"
        )
        for r in rows:
            d_str = " ".join(f"{k}={v * 100:4.1f}%" for k, v in r["by_depth"].items())
            print(
                f"  K={r['K']:2d} | acc={r['acc'] * 100:5.2f}% ce={r['ce']:.4f} "
                f"ece={r['ece']:.4f} E={r['energy_end']:.5f} ({r['latency_ms']:5.1f}ms) | {d_str}"
            )

    out = save_run_metrics(
        args.output_dir,
        f"{args.exp_tag}-multihop",
        {
            "pipeline": "pretrained_factor_graph_ebm",
            "backbone": args.backbone,
            "ebm_params": n_params,
            "train_sec": round(time.perf_counter() - t_tr, 2),
            "hparams": vars(args),
            "stages": stage_logs,
            "eval_d4_zeroshot": {"equilibrium": d4_eq, "descent": d4_rows},
            "eval_d6_zeroshot": {"equilibrium": d6_eq, "descent": d6_rows},
            "eval_d8_zeroshot": {"equilibrium": d8_eq, "descent": d8_rows},
        },
    )
    torch.save(ebm.state_dict(), out.parent / "ebm_pretrained_factor.pt")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
