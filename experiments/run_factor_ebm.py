"""Factor-Graph Compositional EBM: Train on D={0,1,2}, Zero-Shot Generalize to D=4,6,8!

Tests the pure-theory hypothesis:
- Monolithic E(ctx, h_last) hits the 3-way parity saddle at depth=2 (10.2%).
- Factor-Graph EBM decomposes D-hop reasoning into a compositional scalar energy:
      E(c, Z, u_ans) = E_init(c_0, z_0)
                     + sum_{t=1}^D E_step(c_t, z_{t-1}, z_t)
                     + E_readout(c_q, z_D, u_ans)
  with weight-shared local factor E_step across all hops.
- Trained ONLY on D in {0, 1, 2} with zero intermediate labels and zero CoT (only final-answer
  CE through frozen Qwen3-0.6B Coda), then evaluated ZERO-SHOT on the exact untouched 512
  multihop D=4 test benchmark (seed=1042) as well as OOD D=6 and D=8 across K=0..32!
"""

from __future__ import annotations

import argparse
import math
import random
import time
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import compute_ece, save_run_metrics
from latent_posttrain.methods.ebm_factor import FactorGraphEnergyModule
from latent_posttrain.pipelines.common import decode_from_core_seq, encode_prompts_left_padded
from latent_posttrain.pipelines.flow_distill import pick_device
from latent_posttrain.tasks.multihop import generate_multihop_dataset


def _generate_4var_prompts(
    num_samples: int,
    *,
    num_lines: int,
    seed: int,
    d0_cap: float | None = None,
    modulus: int = 10,
) -> tuple[list[str], list[str], list[int]]:
    """Generate 4-variable (a,b,c,d) prompts with `num_lines` sequential updates."""
    rng = random.Random(seed)
    names = ["a", "b", "c", "d"]
    prompts: list[str] = []
    answers: list[str] = []
    depths_out: list[int] = []
    d0_max = num_samples if d0_cap is None else int(num_samples * d0_cap)
    d0_seen = 0
    deep_seen = 0
    deep_target = num_samples - d0_max

    while len(prompts) < num_samples:
        state = {v: rng.randint(0, modulus - 1) for v in names}
        depths = {v: 0 for v in names}
        lines = [f"mod {modulus}; init " + ", ".join(f"{k}={state[k]}" for k in names)]
        for _ in range(num_lines):
            dst = rng.choice(names)
            src = rng.choice(names)
            op = rng.choice(["+", "-"])
            delta = rng.randint(1, modulus - 1)
            src_val = state[src]
            state[dst] = (src_val + delta) % modulus if op == "+" else (src_val - delta) % modulus
            depths[dst] = depths[src] + 1
            lines.append(f"{dst} = ({src} {op} {delta}) mod {modulus}")

        target_var = rng.choice(names)
        dep = depths[target_var]
        if d0_cap is not None and num_lines > 0:
            if dep == 0:
                if d0_seen >= d0_max:
                    continue
                d0_seen += 1
            else:
                if deep_seen >= deep_target:
                    continue
                deep_seen += 1

        lines.append(f"What is {target_var}? Answer:")
        prompts.append("\n".join(lines))
        answers.append(str(state[target_var]))
        depths_out.append(dep)
    return prompts, answers, depths_out


def _tokenize_segments(
    prompts: list[str],
    tokenizer: Any,
    num_lines: int,
) -> dict[str, torch.Tensor | None]:
    """Tokenize each prompt into shift-invariant clause ID tensors `(init, steps, query)`."""
    pad_id = int(tokenizer.pad_token_id or tokenizer.eos_token_id or 0)
    init_seqs: list[list[int]] = []
    step_seqs: list[list[list[int]]] = []
    query_seqs: list[list[int]] = []

    for p in prompts:
        lines = p.splitlines()
        assert len(lines) == num_lines + 2, f"Expected {num_lines + 2} lines, got {len(lines)}"
        init_seqs.append(tokenizer.encode(lines[0], add_special_tokens=False))
        step_seqs.append(
            [tokenizer.encode(lines[1 + t], add_special_tokens=False) for t in range(num_lines)]
        )
        query_seqs.append(tokenizer.encode(lines[-1] + " ", add_special_tokens=False))

    def _pad_2d(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_l = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), max_l), dtype=torch.bool)
        for i, s in enumerate(seqs):
            ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            mask[i, : len(s)] = True
        return ids, mask

    init_ids, init_mask = _pad_2d(init_seqs)
    query_ids, query_mask = _pad_2d(query_seqs)

    step_ids: torch.Tensor | None = None
    step_mask: torch.Tensor | None = None
    if num_lines > 0:
        max_sl = max(len(s) for row in step_seqs for s in row)
        step_ids = torch.full((len(prompts), num_lines, max_sl), pad_id, dtype=torch.long)
        step_mask = torch.zeros((len(prompts), num_lines, max_sl), dtype=torch.bool)
        for i, row in enumerate(step_seqs):
            for t, s in enumerate(row):
                step_ids[i, t, : len(s)] = torch.tensor(s, dtype=torch.long)
                step_mask[i, t, : len(s)] = True

    return {
        "init_ids": init_ids,
        "init_mask": init_mask,
        "step_ids": step_ids,
        "step_mask": step_mask,
        "query_ids": query_ids,
        "query_mask": query_mask,
    }


@torch.no_grad()
def build_factor_split(
    backbone: SplitBackbone,
    tokenizer: Any,
    prompts: list[str],
    answers: list[str],
    depths: list[int],
    *,
    num_lines: int,
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Collect frozen Core `h_seq` + `h0` + shift-invariant clause token IDs."""
    segs = _tokenize_segments(prompts, tokenizer, num_lines)
    h_chunks: list[torch.Tensor] = []
    m_chunks: list[torch.Tensor] = []
    h0_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []

    for start in range(0, len(prompts), batch_size):
        p_b = prompts[start : start + batch_size]
        a_b = answers[start : start + batch_size]
        ids, mask, tgts = encode_prompts_left_padded(
            p_b, a_b, backbone=backbone, tokenizer=tokenizer, max_len=256, device=device
        )
        h_seq = backbone.run_core(
            backbone.run_prelude(ids, attention_mask=mask), attention_mask=mask
        )
        h_chunks.append(h_seq.cpu())
        m_chunks.append(mask.cpu())
        h0_list.append(h_seq[:, -1, :].cpu())
        tgt_list.append(tgts.cpu())

    max_s = max(c.shape[1] for c in h_chunks)
    h_seq_all = torch.cat([F.pad(c, (0, 0, max_s - c.shape[1], 0)) for c in h_chunks], dim=0)
    mask_all = torch.cat([F.pad(m, (max_s - m.shape[1], 0), value=0) for m in m_chunks], dim=0)

    return {
        **segs,
        "h_seq": h_seq_all,
        "ctx_mask": mask_all.bool(),
        "h0": torch.cat(h0_list, dim=0),
        "target_ids": torch.cat(tgt_list, dim=0),
        "depths": depths,
        "num_lines": num_lines,
    }


def _embed_clauses(
    backbone: SplitBackbone,
    data: dict[str, Any],
    idx: torch.Tensor,
    device: torch.device,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
    torch.Tensor,
]:
    with torch.no_grad():
        init_e = backbone.embed_tokens(data["init_ids"][idx].to(device))
        init_m = data["init_mask"][idx].to(device)
        q_e = backbone.embed_tokens(data["query_ids"][idx].to(device))
        q_m = data["query_mask"][idx].to(device)
        if data["step_ids"] is not None:
            step_e = backbone.embed_tokens(data["step_ids"][idx].to(device))
            step_m = data["step_mask"][idx].to(device)
        else:
            step_e, step_m = None, None
    return init_e, init_m, step_e, step_m, q_e, q_m


@torch.no_grad()
def eval_factor_split(
    backbone: SplitBackbone,
    ebm: FactorGraphEnergyModule,
    data: dict[str, Any],
    *,
    k_grid: list[int],
    step_size_z: float,
    step_size_u: float,
    eps_rel: float,
    device: torch.device,
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    ebm.eval()
    n = int(data["h0"].shape[0])
    depths: list[int] = data["depths"]
    rows: list[dict[str, Any]] = []

    # Pre-encode clauses once for all K!
    clause_batches: list[dict[str, torch.Tensor | None]] = []
    for start in range(0, n, batch_size):
        idx = torch.arange(start, min(start + batch_size, n))
        ie, im, se, sm, qe, qm = _embed_clauses(backbone, data, idx, device)
        clause_batches.append(ebm.encode_clauses(ie, im, se, sm, qe, qm))

    for k in k_grid:
        t0 = time.perf_counter()
        confs: list[float] = []
        corrs: list[int] = []
        ces: list[float] = []
        e_ends: list[float] = []

        for b_i, start in enumerate(range(0, n, batch_size)):
            end = min(start + batch_size, n)
            h0_b = data["h0"][start:end].to(device)
            h_seq_b = data["h_seq"][start:end].to(device)
            mask_b = data["ctx_mask"][start:end].to(device)
            tgt_b = data["target_ids"][start:end].to(device)

            if k == 0:
                h_ref = h0_b
                e_end = 0.0
            else:
                h_ref, diag = ebm.refine(
                    clause_batches[b_i],
                    h0_b,
                    steps=k,
                    step_size_z=step_size_z,
                    step_size_u=step_size_u,
                    epsilon=eps_rel,
                    relative_eps=True,
                    create_graph=False,
                )
                e_end = diag["ebm_energy_end"]
            e_ends.append(e_end * (end - start))

            logits = decode_from_core_seq(backbone, h_seq_b, h_ref, attention_mask=mask_b).float()
            ce_v = F.cross_entropy(logits, tgt_b, reduction="none")
            probs = torch.softmax(logits, dim=-1)
            cf_v, pr_v = probs.max(dim=-1)
            confs.extend(cf_v.cpu().tolist())
            corrs.extend((pr_v == tgt_b).to(torch.int64).cpu().tolist())
            ces.extend(ce_v.cpu().tolist())

        dt_ms = (time.perf_counter() - t0) * 1000.0
        by_d = {}
        for dep in sorted(set(depths)):
            idxs = [i for i, dd in enumerate(depths) if dd == dep]
            by_d[f"d{dep}"] = round(sum(corrs[i] for i in idxs) / len(idxs), 4)
        rows.append(
            {
                "K": k,
                "acc": round(sum(corrs) / n, 4),
                "ce": round(sum(ces) / n, 4),
                "ece": round(compute_ece(confs, corrs), 4),
                "energy_end": round(sum(e_ends) / n, 5),
                "latency_ms": round(dt_ms, 1),
                "by_depth": by_d,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Factor-Graph Compositional EBM (OOD D=4,6,8)")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--d-z", type=int, default=256)
    parser.add_argument("--d-seg", type=int, default=256)
    parser.add_argument("--phase1-steps", type=int, default=2500)
    parser.add_argument("--phase2-steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--step-size-z", type=float, default=0.45)
    parser.add_argument("--step-size-u", type=float, default=0.35)
    parser.add_argument("--eps-rel", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="factor-graph-ebm-ood")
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

    # 1. Build training splits ONLY for D in {0, 1, 2} (ZERO D=4, D=6, D=8 training data!).
    t0 = time.perf_counter()
    p0, a0, dep0 = _generate_4var_prompts(8000, num_lines=0, seed=5000)
    p1, a1, dep1 = _generate_4var_prompts(16000, num_lines=1, seed=5001, d0_cap=0.20)
    p2, a2, dep2 = _generate_4var_prompts(16000, num_lines=2, seed=5002, d0_cap=0.10)
    tr_splits = {
        0: build_factor_split(backbone, tokenizer, p0, a0, dep0, num_lines=0, device=device),
        1: build_factor_split(backbone, tokenizer, p1, a1, dep1, num_lines=1, device=device),
        2: build_factor_split(backbone, tokenizer, p2, a2, dep2, num_lines=2, device=device),
    }

    # 2. Build exact untouched 512 multihop D=4 benchmark (seed=1042) + OOD D=6 & D=8!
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

    ev_d4 = build_factor_split(
        backbone, tokenizer, p4_ev, a4_ev, dep4_ev, num_lines=4, device=device
    )
    ev_d6 = build_factor_split(
        backbone, tokenizer, p6_ev, a6_ev, dep6_ev, num_lines=6, device=device
    )
    ev_d8 = build_factor_split(
        backbone, tokenizer, p8_ev, a8_ev, dep8_ev, num_lines=8, device=device
    )
    print(f"[collect] D=0,1,2 train (40k) + D=4,6,8 eval in {time.perf_counter() - t0:.1f}s")

    m_cfg = MethodConfig(
        name="ebm",
        steps=8,
        ebm_step_size=args.step_size_u,
        ebm_epsilon=args.eps_rel,
        ebm_dropout=0.05,
    )
    ebm = FactorGraphEnergyModule(
        backbone.hidden_size, m_cfg, d_z=args.d_z, d_seg=args.d_seg, seg_layers=2
    ).to(device=device, dtype=torch.float32)
    rms_scale = ebm.set_latent_scale(tr_splits[1]["h0"])
    u_mean_vec = (tr_splits[1]["h0"].float().mean(dim=0, keepdim=True) / rms_scale).to(device)
    n_params = sum(p.numel() for p in ebm.parameters())
    print(f"[factor-ebm] params={n_params / 1e6:.2f}M rms_scale={rms_scale:.3f}")

    total_steps = args.phase1_steps + args.phase2_steps
    opt = torch.optim.AdamW(ebm.parameters(), lr=args.lr, weight_decay=0.01)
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
        ("P1-D0+D1", args.phase1_steps, [0, 1], [0.20, 0.80]),
        ("P2-D0+D1+D2", args.phase2_steps, [0, 1, 2], [0.10, 0.45, 0.45]),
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
            ie, im, se, sm, qe, qm = _embed_clauses(backbone, tr, idx, device)
            h0_b = tr["h0"][idx].to(device)
            h_seq_b = tr["h_seq"][idx].to(device)
            mask_b = tr["ctx_mask"][idx].to(device)
            tgt_b = tr["target_ids"][idx].to(device)

            clauses = ebm.encode_clauses(ie, im, se, sm, qe, qm)

            # Force canonical latent state learning (cannot free-ride on h0 for d0!):
            # 60% of the time replace u0 with dataset mean during training.
            u0_real = h0_b.float() / rms_scale
            drop_mask = (torch.rand((args.batch_size, 1), device=device) < 0.60)
            u0_train = torch.where(drop_mask, u_mean_vec.expand_as(u0_real), u0_real)

            # Unroll K steps proportional to chain length so gradient wave reaches readout.
            k_train = 6 + 3 * d_pick
            h_k, _ = ebm.refine(
                clauses,
                h0_b,
                steps=k_train,
                step_size_z=args.step_size_z,
                step_size_u=args.step_size_u,
                epsilon=args.eps_rel,
                relative_eps=True,
                create_graph=True,
                u0_override=u0_train,
            )
            logits = decode_from_core_seq(backbone, h_seq_b, h_k, attention_mask=mask_b)
            loss = F.cross_entropy(logits.float(), tgt_b)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ebm.parameters(), 1.0)
            opt.step()
            sched.step()
            ema_ce = 0.95 * ema_ce + 0.05 * float(loss.detach())

            if step_i % max(250, n_st // 5) == 0 or step_i == n_st:
                print(
                    f"  [{p_name} {step_i:4d}/{n_st} ({time.perf_counter() - t_p:5.1f}s)] "
                    f"ema_ce={ema_ce:.4f} step_ce={float(loss.detach()):.4f} (D={d_pick})"
                )

        # Snapshot ZERO-SHOT on D=4 right after phase!
        snap = eval_factor_split(
            backbone,
            ebm,
            ev_d4,
            k_grid=[16],
            step_size_z=args.step_size_z,
            step_size_u=args.step_size_u,
            eps_rel=args.eps_rel,
            device=device,
        )[0]
        d_str = " ".join(f"{k}={v * 100:4.1f}%" for k, v in snap["by_depth"].items())
        print(
            f"  >>> ZERO-SHOT D=4 (K=16) after {p_name}: "
            f"acc={snap['acc'] * 100:.2f}% ce={snap['ce']:.4f} | {d_str}"
        )
        stage_logs.append({"phase": p_name, "d4_zeroshot_k16": snap})

    k_grid = [0, 1, 2, 4, 6, 8, 12, 16, 24, 32]
    res_d4 = eval_factor_split(
        backbone, ebm, ev_d4, k_grid=k_grid, step_size_z=args.step_size_z,
        step_size_u=args.step_size_u, eps_rel=args.eps_rel, device=device,
    )
    res_d6 = eval_factor_split(
        backbone, ebm, ev_d6, k_grid=k_grid, step_size_z=args.step_size_z,
        step_size_u=args.step_size_u, eps_rel=args.eps_rel, device=device,
    )
    res_d8 = eval_factor_split(
        backbone, ebm, ev_d8, k_grid=k_grid, step_size_z=args.step_size_z,
        step_size_u=args.step_size_u, eps_rel=args.eps_rel, device=device,
    )

    for title, rows in [
        ("ZERO-SHOT OOD multihop D=4 (512 exact benchmark)", res_d4),
        ("ZERO-SHOT OOD multihop D=6 (256)", res_d6),
        ("ZERO-SHOT OOD multihop D=8 (256)", res_d8),
    ]:
        print(f"\n=== {title} ===")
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
            "pipeline": "factor_graph_ebm",
            "backbone": args.backbone,
            "ebm_params": n_params,
            "train_sec": round(time.perf_counter() - t_tr, 2),
            "hparams": vars(args),
            "stages": stage_logs,
            "eval_d4_zeroshot": res_d4,
            "eval_d6_zeroshot": res_d6,
            "eval_d8_zeroshot": res_d8,
        },
    )
    torch.save(ebm.state_dict(), out.parent / "ebm_factor.pt")
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
