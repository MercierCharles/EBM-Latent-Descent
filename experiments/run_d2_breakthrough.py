"""Resume the 65.82% Replay-Curriculum flagship checkpoint to crack depth=2 (target 80-90%+).

Key insight:
- The flagship checkpoint already masters d0=100% and d1=78% (D1-4v=100%), but random D=2
  prompts only contain ~15% true depth=2 chains, so d2 barely saw ~100 effective steps.
- We collect pure depth=2 4-variable caches (2-line and 3-line, ~80s total) and resume from
  the flagship checkpoint with progressive replay so d1 stays locked near 85-100% while d2
  composes 2-hop chains cleanly onto the untouched 512-sample multihop D=4 test split.
"""

from __future__ import annotations

import argparse
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from run_pretrained_ebm import _compute_multihop_eval_depths, evaluate_full
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.ebm_pretrained import PretrainedEnergyModule
from latent_posttrain.pipelines.common import TaskSample, decode_from_core_seq
from latent_posttrain.pipelines.ebm_descent import collect_ebm_pairs
from latent_posttrain.pipelines.flow_distill import pick_device


def generate_pure_d2_4var_samples(
    n_want: int,
    *,
    num_lines: int,
    seed: int,
    modulus: int = 10,
) -> list[TaskSample]:
    """Generate 4-variable (a,b,c,d) prompts guaranteed to have effective target depth == 2."""
    rng = random.Random(seed)
    names = ["a", "b", "c", "d"]
    out: list[TaskSample] = []

    while len(out) < n_want:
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

        d2_vars = [v for v in names if depths[v] == 2]
        if not d2_vars:
            continue
        target_var = rng.choice(d2_vars)
        lines.append(f"What is {target_var}? Answer:")
        prompt = "\n".join(lines)
        ans = str(state[target_var])
        out.append(
            TaskSample(
                direct_prompt=prompt,
                cot_prompt=prompt,
                wrong_cot_prompt=prompt,
                answer=ans,
            )
        )
    return out


def ensure_pure_d2_caches(
    backbone: SplitBackbone,
    tokenizer: Any,
    device: torch.device,
    *,
    n_per_stage: int = 16000,
) -> dict[str, dict[str, Any]]:
    caches: dict[str, dict[str, Any]] = {}
    for key, num_lines, seed in [("L2_d2", 2, 8202), ("L3_d2", 3, 8303)]:
        path = Path(f"data/ebm_qwen06b_L22_multihop4v_{key}_{n_per_stage // 1000}k.pt")
        if path.exists():
            print(f"[cache] loading {path}")
            caches[key] = torch.load(path, weights_only=False)["train"]
        else:
            t0 = time.perf_counter()
            samples = generate_pure_d2_4var_samples(n_per_stage, num_lines=num_lines, seed=seed)
            tr_data = collect_ebm_pairs(
                backbone,
                tokenizer,
                samples,
                max_len=128,
                device=device,
                batch_size=128,
                ctx_source="core",
                keep_h_seq=True,
                direct_only=True,
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"train": tr_data}, path)
            print(f"[cache] collected {path} ({n_per_stage}) in {time.perf_counter() - t0:.1f}s")
            caches[key] = tr_data
    return caches


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume flagship EBM to crack depth=2")
    parser.add_argument(
        "--resume-ckpt",
        default="runs/20261226-094927-pretrained-ebm-replay-4v-L4-multihop/ebm_pretrained.pt",
    )
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--num-ctx-layers", type=int, default=4)
    parser.add_argument("--n-per-stage", type=int, default=16000)
    parser.add_argument("--stage-steps", default="1500,1200,1500")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ctx-lr", type=float, default=1.2e-4)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--unroll-steps", type=int, default=8)
    parser.add_argument("--step-size", type=float, default=0.25)
    parser.add_argument("--eps-rel", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="pretrained-ebm-d2-breakthrough")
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

    # Load pure-d2 2-line and 3-line caches + existing D1, D4 caches.
    pools = ensure_pure_d2_caches(backbone, tokenizer, device, n_per_stage=args.n_per_stage)
    pools["D1"] = torch.load(
        "data/ebm_qwen06b_L22_multihop4v_L1_16k.pt", weights_only=False
    )["train"]
    pools["D4"] = torch.load(
        "data/ebm_qwen06b_L22_multihopD4_32k_direct.pt", weights_only=False
    )["train"]
    eval_data = torch.load(
        "data/ebm_qwen06b_L22_multihopD4_8k.pt", weights_only=False
    )["eval"]
    eval_depths = _compute_multihop_eval_depths(int(eval_data["h0"].shape[0]), 4, args.seed + 1000)

    # Hold out 256 samples of L2_d2 to watch pure 2-line depth=2 mastery directly!
    val_n = 256
    l2_d2_val = {
        k: (v[-val_n:] if isinstance(v, torch.Tensor) else v) for k, v in pools["L2_d2"].items()
    }
    pools["L2_d2"] = {
        k: (v[:-val_n] if isinstance(v, torch.Tensor) else v) for k, v in pools["L2_d2"].items()
    }

    # Build a D4 depth-weighted sampler (heavy on d2 + d1/d0 replay) for Stage 7.
    d4_depths = _compute_multihop_eval_depths(int(pools["D4"]["h0"].shape[0]), 4, args.seed)
    d4_dw = [0.10, 0.25, 0.55, 0.08, 0.02]
    d4_counts = [max(1, sum(1 for d in d4_depths if d == dep)) for dep in range(len(d4_dw))]
    d4_probs = torch.tensor(
        [(d4_dw[d] / d4_counts[d]) if d < len(d4_dw) else 0.0 for d in d4_depths],
        dtype=torch.float32,
    )
    d4_probs = d4_probs / d4_probs.sum()

    m_cfg = MethodConfig(
        name="ebm",
        steps=args.unroll_steps,
        ebm_d_model=512,
        ebm_score_layers=2,
        ebm_dropout=0.05,
        ebm_step_size=args.step_size,
        ebm_epsilon=args.eps_rel,
    )
    ebm = PretrainedEnergyModule(
        backbone, m_cfg, num_ctx_layers=args.num_ctx_layers, xattn_gamma=1.0
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    sd = torch.load(args.resume_ckpt, weights_only=True, map_location=device)
    ebm.load_state_dict(sd)
    print(f"[resume] Loaded flagship checkpoint: {args.resume_ckpt}")

    steps_list = [int(s) for s in args.stage_steps.split(",") if s]
    assert len(steps_list) == 3
    total_steps = sum(steps_list)

    mixtures: list[tuple[str, dict[str, float]]] = [
        ("S5-L2-pure-d2", {"L2_d2": 0.65, "D1": 0.15, "D4": 0.20}),
        ("S6-L3-pure-d2", {"L3_d2": 0.50, "L2_d2": 0.15, "D1": 0.10, "D4": 0.25}),
        ("S7-D4-d2-heavy", {"D4_w": 0.50, "D4": 0.25, "L3_d2": 0.15, "L2_d2": 0.10}),
    ]

    opt = torch.optim.AdamW(
        ebm.parameter_groups(ctx_lr=args.ctx_lr, head_lr=args.head_lr, weight_decay=0.01)
    )
    warmup = 100

    def _lr_mult(gstep: int) -> float:
        if gstep < warmup:
            return float(gstep + 1) / float(warmup)
        prog = (gstep - warmup) / max(1, total_steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    rng = random.Random(args.seed + 99)
    t_all = time.perf_counter()
    stage_logs: list[dict[str, Any]] = []

    for (s_name, mix), n_st in zip(mixtures, steps_list, strict=True):
        print(f"\n--- {s_name} ({n_st} steps, mix={mix}) ---")
        ebm.train()
        keys = list(mix.keys())
        weights = [mix[k] for k in keys]
        t_st = time.perf_counter()
        ema_ce = 1.50

        for local_step in range(1, n_st + 1):
            pick = rng.choices(keys, weights=weights, k=1)[0]
            if pick == "D4_w":
                tr = pools["D4"]
                idx = torch.multinomial(d4_probs, args.batch_size, replacement=True)
            else:
                tr = pools[pick]
                idx = torch.randint(0, int(tr["h0"].shape[0]), (args.batch_size,))

            ctx_b = tr["ctx_seq"][idx].to(device)
            mask_b = tr["ctx_mask"][idx].to(device)
            h0_b = tr["h0"][idx].to(device)
            h_seq_b = tr["h_seq"][idx].to(device)
            tgt_b = tr["target_ids"][idx].to(device)

            mem = ebm.encode_context(backbone, ctx_b, ctx_mask=mask_b)
            k_u = int(torch.randint(2, args.unroll_steps + 1, (1,)).item())
            h_k, _ = ebm.refine_from_mem(
                mem,
                h0_b,
                steps=k_u,
                step_size=args.step_size,
                epsilon=args.eps_rel,
                relative_eps=True,
                ctx_mask=mask_b,
                create_graph=True,
            )
            logits = decode_from_core_seq(backbone, h_seq_b, h_k, attention_mask=mask_b)
            loss = F.cross_entropy(logits.float(), tgt_b)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ebm.parameters(), 1.0)
            opt.step()
            sched.step()
            ema_ce = 0.95 * ema_ce + 0.05 * float(loss.detach())

            if local_step % max(100, n_st // 5) == 0 or local_step == n_st:
                print(
                    f"  [{s_name} {local_step:4d}/{n_st} ({time.perf_counter() - t_st:5.1f}s)] "
                    f"ema_ce={ema_ce:.4f} step_ce={float(loss.detach()):.4f} ({pick})"
                )

        snap_d2 = evaluate_full(
            backbone,
            ebm,
            l2_d2_val,
            device=device,
            k_grid=[4],
            eps_grid=[0.8],
            step_size=args.step_size,
            rerank_n=4,
        )["descent"][0]
        snap_d4 = evaluate_full(
            backbone,
            ebm,
            eval_data,
            device=device,
            k_grid=[4],
            eps_grid=[0.8],
            step_size=args.step_size,
            rerank_n=4,
            eval_depths=eval_depths,
        )["descent"][0]
        d_str = " ".join(f"{k}={v * 100:4.1f}%" for k, v in snap_d4["by_depth"].items())
        print(
            f"  >>> After {s_name}: L2-pure-d2 acc={snap_d2['acc'] * 100:.1f}% "
            f"(ce={snap_d2['ce']:.3f}) | D4-test acc={snap_d4['acc'] * 100:.2f}% "
            f"(ce={snap_d4['ce']:.4f}) | {d_str}"
        )
        stage_logs.append(
            {
                "stage": s_name,
                "steps": n_st,
                "train_sec": round(time.perf_counter() - t_st, 2),
                "l2_d2_val_acc": snap_d2["acc"],
                "d4_eval_acc": snap_d4["acc"],
                "d4_eval_ce": snap_d4["ce"],
                "d4_by_depth": snap_d4["by_depth"],
            }
        )

    eval_res = evaluate_full(
        backbone,
        ebm,
        eval_data,
        device=device,
        k_grid=[0, 1, 2, 4, 8, 16, 32],
        eps_grid=[0.8, 1.5, 2.5],
        step_size=args.step_size,
        rerank_n=16,
        eval_depths=eval_depths,
    )

    print(f"\n=== d2-Breakthrough Results ({args.exp_tag}) ===")
    print(f"Total time: {time.perf_counter() - t_all:.1f}s | geometry={eval_res['geometry']}")
    for row in eval_res["descent"]:
        d_str = " | " + " ".join(f"{k}={v * 100:4.1f}%" for k, v in row["by_depth"].items())
        print(
            f"  {row['mode']:11s} K={row['K']:2d} eps={row['eps_rel']:.2f} | "
            f"acc={row['acc']:.4f} ce={row['ce']:.4f} ece={row['ece']:.4f} "
            f"drop={row['mean_energy_drop']:.4f} ({row['latency_ms']:.1f}ms){d_str}"
        )
    rr = eval_res["rerank"]
    print(
        f"  {rr['mode']:11s} N={rr['N']:2d}          | "
        f"acc={rr['acc']:.4f} ce={rr['ce']:.4f} ece={rr['ece']:.4f} ({rr['latency_ms']:.1f}ms)"
    )
    print(f"  selective_prediction={eval_res['selective_prediction']}")

    out = save_run_metrics(
        args.output_dir,
        f"{args.exp_tag}-multihop",
        {
            "pipeline": "d2_breakthrough_pretrained_ebm",
            "backbone": args.backbone,
            "resumed_from": args.resume_ckpt,
            "hparams": vars(args),
            "stages": stage_logs,
            "eval": eval_res,
        },
    )
    ckpt_path = out.parent / "ebm_pretrained.pt"
    torch.save(ebm.state_dict(), ckpt_path)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
