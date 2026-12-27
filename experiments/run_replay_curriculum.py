"""Continuous Replay-Curriculum Pretrained EBM on multihop D=4.

Fixes the two bottlenecks identified in earlier curriculum runs:
1. All curriculum stages (D=1, D=2, D=3, D=4) use the EXACT same 4 variables (a,b,c,d)
   and prompt format as the target D=4 test benchmark.
2. Uses a SINGLE persistent AdamW optimizer + progressive replay mixing across stages
   so earlier-stage modular-arithmetic circuits are never forgotten.

Evaluates on the exact untouched 512-sample multihop D=4 test split (seed=1042).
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


def generate_4var_stage_samples(
    n_want: int,
    *,
    num_lines: int,
    seed: int,
    d0_cap: float = 0.15,
    modulus: int = 10,
) -> list[TaskSample]:
    """Generate 4-variable (a,b,c,d) multihop prompts with `num_lines` sequential updates."""
    rng = random.Random(seed)
    names = ["a", "b", "c", "d"]
    d0_max = int(n_want * d0_cap)
    d0_list: list[TaskSample] = []
    deep_list: list[TaskSample] = []

    while len(d0_list) < d0_max or len(deep_list) < n_want - d0_max:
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
        lines.append(f"What is {target_var}? Answer:")
        prompt = "\n".join(lines)
        ans = str(state[target_var])
        sample = TaskSample(
            direct_prompt=prompt,
            cot_prompt=prompt,
            wrong_cot_prompt=prompt,
            answer=ans,
        )
        if depths[target_var] == 0:
            if len(d0_list) < d0_max:
                d0_list.append(sample)
        else:
            if len(deep_list) < n_want - d0_max:
                deep_list.append(sample)

    combined = deep_list + d0_list
    rng.shuffle(combined)
    return combined


def ensure_stage_caches(
    backbone: SplitBackbone,
    tokenizer: Any,
    device: torch.device,
    *,
    n_per_stage: int = 16000,
) -> dict[int, dict[str, Any]]:
    """Collect or load cached 4-variable D=1, D=2, D=3 direct-only caches."""
    caches: dict[int, dict[str, Any]] = {}
    for d_lines, seed in [(1, 7101), (2, 7202), (3, 7303)]:
        path = Path(f"data/ebm_qwen06b_L22_multihop4v_L{d_lines}_{n_per_stage // 1000}k.pt")
        if path.exists():
            print(f"[cache] loading {path}")
            caches[d_lines] = torch.load(path, weights_only=False)["train"]
        else:
            t0 = time.perf_counter()
            samples = generate_4var_stage_samples(
                n_per_stage, num_lines=d_lines, seed=seed, d0_cap=0.15
            )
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
            caches[d_lines] = tr_data
    return caches


def main() -> None:
    parser = argparse.ArgumentParser(description="Continuous Replay-Curriculum Pretrained EBM")
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--core-layers", type=int, default=16)
    parser.add_argument("--num-ctx-layers", type=int, default=4)
    parser.add_argument("--xattn-gamma", type=float, default=1.0)
    parser.add_argument("--d4-train-cache", default="data/ebm_qwen06b_L22_multihopD4_32k_direct.pt")
    parser.add_argument("--d4-eval-cache", default="data/ebm_qwen06b_L22_multihopD4_8k.pt")
    parser.add_argument("--n-per-stage", type=int, default=16000)
    parser.add_argument("--stage-steps", default="1500,1000,1000,1500")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ctx-lr", type=float, default=2e-4)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--unroll-steps", type=int, default=8)
    parser.add_argument("--step-size", type=float, default=0.25)
    parser.add_argument("--eps-rel", type=float, default=1.5)
    parser.add_argument("--ebm-d-model", type=int, default=512)
    parser.add_argument("--ebm-dropout", type=float, default=0.05)
    parser.add_argument("--k-grid", default="0,1,2,4,8,16,32")
    parser.add_argument("--eps-grid", default="0.8,1.5,2.5")
    parser.add_argument("--rerank-n", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--exp-tag", default="pretrained-ebm-replay-4v")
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

    # Load all 4 stages (D=1,2,3 4-var + D=4 32k) and untouched D=4 512 eval.
    stage_data = ensure_stage_caches(backbone, tokenizer, device, n_per_stage=args.n_per_stage)
    print(f"[cache] loading {args.d4_train_cache}")
    stage_data[4] = torch.load(args.d4_train_cache, weights_only=False)["train"]
    eval_data = torch.load(args.d4_eval_cache, weights_only=False)["eval"]
    eval_depths = _compute_multihop_eval_depths(int(eval_data["h0"].shape[0]), 4, args.seed + 1000)

    # Also build a quick 256-sample 4-var D=1 validation slice to verify 1-hop mastery!
    d1_val_n = 256
    d1_val = {
        k: (v[-d1_val_n:] if isinstance(v, torch.Tensor) else v)
        for k, v in stage_data[1].items()
    }
    stage_data[1] = {
        k: (v[:-d1_val_n] if isinstance(v, torch.Tensor) else v)
        for k, v in stage_data[1].items()
    }

    m_cfg = MethodConfig(
        name="ebm",
        steps=args.unroll_steps,
        ebm_d_model=args.ebm_d_model,
        ebm_score_layers=2,
        ebm_dropout=args.ebm_dropout,
        ebm_step_size=args.step_size,
        ebm_epsilon=args.eps_rel,
    )
    ebm = PretrainedEnergyModule(
        backbone,
        m_cfg,
        num_ctx_layers=args.num_ctx_layers,
        xattn_gamma=args.xattn_gamma,
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    ebm.set_latent_scale(stage_data[4]["h0"])
    n_params = sum(p.numel() for p in ebm.parameters())

    steps_per_stage = [int(s) for s in args.stage_steps.split(",") if s]
    assert len(steps_per_stage) == 4
    total_steps = sum(steps_per_stage)

    # Progressive replay mixtures: (stage_name, {num_lines: probability})
    mixtures: list[tuple[str, dict[int, float]]] = [
        ("S1-D1-mastery", {1: 1.0}),
        ("S2-D2+replay", {1: 0.30, 2: 0.70}),
        ("S3-D3+replay", {1: 0.15, 2: 0.25, 3: 0.60}),
        ("S4-D4+replay", {1: 0.10, 2: 0.15, 3: 0.20, 4: 0.55}),
    ]

    # SINGLE persistent AdamW optimizer + smooth global cosine schedule (NO resets!).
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
    print(
        f"[replay-ebm] backbone={args.backbone} ctx_layers={len(ebm.ctx_layers)} "
        f"params={n_params / 1e6:.2f}M total_steps={total_steps} bs={args.batch_size}"
    )

    rng = random.Random(args.seed)
    global_step = 0
    t_all = time.perf_counter()
    stage_logs: list[dict[str, Any]] = []

    for (s_name, mix), n_st in zip(mixtures, steps_per_stage, strict=True):
        print(f"\n--- {s_name} ({n_st} steps, mix={mix}) ---")
        ebm.train()
        keys = list(mix.keys())
        weights = [mix[k] for k in keys]
        t_st = time.perf_counter()
        ema_ce = 2.30

        for local_step in range(1, n_st + 1):
            d_choice = rng.choices(keys, weights=weights, k=1)[0]
            tr = stage_data[d_choice]
            n_tr = int(tr["h0"].shape[0])
            idx = torch.randint(0, n_tr, (args.batch_size,))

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
            global_step += 1
            ema_ce = 0.95 * ema_ce + 0.05 * float(loss.detach())

            if local_step % max(100, n_st // 5) == 0 or local_step == n_st:
                print(
                    f"  [{s_name} {local_step:4d}/{n_st} ({time.perf_counter() - t_st:5.1f}s)] "
                    f"ema_ce={ema_ce:.4f} step_ce={float(loss.detach()):.4f} (D={d_choice})"
                )

        # Stage-end snapshot on D=1 val AND target D=4 512 eval!
        snap_d1 = evaluate_full(
            backbone,
            ebm,
            d1_val,
            device=device,
            k_grid=[8],
            eps_grid=[args.eps_rel],
            step_size=args.step_size,
            rerank_n=4,
        )["descent"][0]
        snap_d4 = evaluate_full(
            backbone,
            ebm,
            eval_data,
            device=device,
            k_grid=[8],
            eps_grid=[args.eps_rel],
            step_size=args.step_size,
            rerank_n=4,
            eval_depths=eval_depths,
        )["descent"][0]
        d_str = " ".join(f"{k}={v * 100:4.1f}%" for k, v in snap_d4["by_depth"].items())
        print(
            f"  >>> After {s_name}: D1-4v acc={snap_d1['acc'] * 100:.1f}% "
            f"(ce={snap_d1['ce']:.3f}) | D4-test acc={snap_d4['acc'] * 100:.2f}% "
            f"(ce={snap_d4['ce']:.4f}) | {d_str}"
        )
        stage_logs.append(
            {
                "stage": s_name,
                "steps": n_st,
                "train_sec": round(time.perf_counter() - t_st, 2),
                "d1_val_acc": snap_d1["acc"],
                "d4_eval_acc": snap_d4["acc"],
                "d4_eval_ce": snap_d4["ce"],
                "d4_by_depth": snap_d4["by_depth"],
            }
        )

    k_grid = [int(s) for s in args.k_grid.split(",") if s]
    eps_grid = [float(s) for s in args.eps_grid.split(",") if s]
    eval_res = evaluate_full(
        backbone,
        ebm,
        eval_data,
        device=device,
        k_grid=k_grid,
        eps_grid=eps_grid,
        step_size=args.step_size,
        rerank_n=args.rerank_n,
        eval_depths=eval_depths,
    )

    print(f"\n=== Continuous Replay-Curriculum Results ({args.exp_tag}) ===")
    print(f"Total time: {time.perf_counter() - t_all:.1f}s | geometry={eval_res['geometry']}")
    for row in eval_res["descent"]:
        d_str = " | " + " ".join(f"{k}={v * 100:4.1f}%" for k, v in row["by_depth"].items())
        cos_str = (
            f" cos={row['cos_hpos']:.4f} dist={row['rel_dist_hpos']:.3f}"
            if "cos_hpos" in row
            else ""
        )
        print(
            f"  {row['mode']:11s} K={row['K']:2d} eps={row['eps_rel']:.2f} | "
            f"acc={row['acc']:.4f} ce={row['ce']:.4f} ece={row['ece']:.4f}{cos_str} "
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
            "pipeline": "replay_curriculum_pretrained_ebm",
            "backbone": args.backbone,
            "ebm_params": n_params,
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
