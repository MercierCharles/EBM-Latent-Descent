from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig, load_config
from latent_posttrain.eval.metrics import compute_ece, save_run_metrics
from latent_posttrain.methods.flow import LatentFlowMatchingModule
from latent_posttrain.pipelines.common import (
    TaskSample,
    build_task_samples,
    decode_bottleneck_logits,
    encode_prompt_and_target_token,
    extract_bottleneck,
)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def extract_cot_latent_pairs(
    backbone: SplitBackbone,
    tokenizer: Any | None,
    samples: list[TaskSample],
    *,
    max_len: int,
    device: torch.device,
) -> dict[str, Any]:
    """Extract (p_direct, h0_direct, z_target_cot, target_id, direct_ids) per sample."""
    p_list: list[torch.Tensor] = []
    h0_list: list[torch.Tensor] = []
    zt_list: list[torch.Tensor] = []
    target_ids: list[int] = []
    direct_id_seqs: list[torch.Tensor] = []
    teacher_correct = 0
    direct_correct = 0

    for sample in samples:
        d_ids, tgt_id = encode_prompt_and_target_token(
            sample.direct_prompt,
            sample.answer,
            backbone=backbone,
            tokenizer=tokenizer,
            max_len=max_len,
            device=device,
        )
        c_ids, _ = encode_prompt_and_target_token(
            sample.cot_prompt,
            sample.answer,
            backbone=backbone,
            tokenizer=tokenizer,
            max_len=max_len * 2,
            device=device,
        )
        p_d, h0_d = extract_bottleneck(backbone, d_ids)
        _, z_t = extract_bottleneck(backbone, c_ids)

        # Quick reference accuracy of frozen direct vs frozen CoT teacher.
        d_logits = decode_bottleneck_logits(backbone, d_ids, h0_d)
        c_logits = decode_bottleneck_logits(backbone, c_ids, z_t)
        if int(d_logits.argmax(dim=-1).item()) == tgt_id:
            direct_correct += 1
        if int(c_logits.argmax(dim=-1).item()) == tgt_id:
            teacher_correct += 1

        p_list.append(p_d.cpu())
        h0_list.append(h0_d.cpu())
        zt_list.append(z_t.cpu())
        target_ids.append(tgt_id)
        direct_id_seqs.append(d_ids.cpu())

    n = max(len(samples), 1)
    return {
        "p": torch.cat(p_list, dim=0),  # (N, d)
        "h0": torch.cat(h0_list, dim=0),  # (N, d)
        "z_target": torch.cat(zt_list, dim=0),  # (N, d)
        "target_ids": torch.tensor(target_ids, dtype=torch.long),
        "direct_ids": direct_id_seqs,
        "direct_baseline_acc": direct_correct / n,
        "teacher_cot_acc": teacher_correct / n,
    }


def train_flow_distill(
    backbone: SplitBackbone,
    flow: LatentFlowMatchingModule,
    train_data: dict[str, Any],
    *,
    device: torch.device,
    stage_a_steps: int = 100,
    stage_b_steps: int = 30,
    batch_size: int = 16,
    lr: float = 3e-4,
    ode_steps_stage_b: int = 4,
) -> dict[str, float]:
    """2-stage CoT -> Latent Flow Matching training.

    Stage A: Pure Rectified Flow MSE transporting h0 + sigma*eps -> z_target (instant on GPU).
    Stage B: End-to-end answer-token CE calibration through frozen Coda so `alpha` opens cleanly.
    """
    p_all = train_data["p"].to(device)
    h0_all = train_data["h0"].to(device)
    zt_all = train_data["z_target"].to(device)
    tgt_all = train_data["target_ids"].to(device)
    direct_ids = train_data["direct_ids"]
    n = p_all.shape[0]
    bs = min(batch_size, n)

    # Stage A: Pure Rectified Flow MSE
    flow.train()
    opt_a = torch.optim.AdamW(flow.parameters(), lr=lr, weight_decay=0.01)
    stage_a_loss = 0.0
    for _ in range(stage_a_steps):
        idx = torch.randint(0, n, (bs,), device=device)
        p_b = p_all[idx].unsqueeze(1)
        h0_b = h0_all[idx].unsqueeze(1)
        zt_b = zt_all[idx].unsqueeze(1)
        loss, _ = flow.compute_flow_loss(p_b, h0_b, zt_b)
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        opt_a.step()
        stage_a_loss = float(loss.detach())

    # Stage B: End-to-end Coda CE calibration (activates `alpha` smoothly)
    opt_b = torch.optim.AdamW(
        [
            {"params": [flow.alpha], "lr": lr * 5.0},
            {
                "params": [p for name, p in flow.named_parameters() if name != "alpha"],
                "lr": lr * 0.2,
            },
        ],
        weight_decay=0.01,
    )
    stage_b_loss = 0.0
    for step in range(stage_b_steps):
        i = step % n
        d_ids = direct_ids[i].to(device)
        p_i = p_all[i : i + 1].unsqueeze(1)
        h0_i = h0_all[i : i + 1].unsqueeze(1)
        refined, _ = flow.integrate(p_i, h0_i, steps=ode_steps_stage_b)
        logits = decode_bottleneck_logits(backbone, d_ids, refined.squeeze(1))
        ce = F.cross_entropy(logits.float(), tgt_all[i : i + 1])
        opt_b.zero_grad(set_to_none=True)
        ce.backward()
        torch.nn.utils.clip_grad_norm_(flow.parameters(), 1.0)
        opt_b.step()
        stage_b_loss = float(ce.detach())

    return {
        "stage_a_flow_mse": round(stage_a_loss, 5),
        "stage_b_coda_ce": round(stage_b_loss, 5),
        "flow_alpha": round(float(flow.alpha.detach().item()), 5),
    }


@torch.no_grad()
def eval_flow_sweep(
    backbone: SplitBackbone,
    flow: LatentFlowMatchingModule,
    eval_data: dict[str, Any],
    *,
    step_grid: list[int],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Sweep ODE steps N in {0, 1, 2, 4, 8, ...} on held-out no-CoT prompts."""
    flow.eval()
    p_all = eval_data["p"].to(device)
    h0_all = eval_data["h0"].to(device)
    zt_all = eval_data["z_target"].to(device)
    tgt_all = eval_data["target_ids"].to(device)
    direct_ids = eval_data["direct_ids"]
    n = p_all.shape[0]
    rows: list[dict[str, Any]] = []

    for n_steps in step_grid:
        t0 = time.perf_counter()
        confs: list[float] = []
        corrs: list[int] = []
        ces: list[float] = []
        cos_sims: list[float] = []

        for i in range(n):
            p_i = p_all[i : i + 1].unsqueeze(1)
            h0_i = h0_all[i : i + 1].unsqueeze(1)
            refined, _ = flow.integrate(p_i, h0_i, steps=n_steps)
            r_vec = refined.squeeze(1)
            logits = decode_bottleneck_logits(backbone, direct_ids[i].to(device), r_vec)
            ce = float(F.cross_entropy(logits.float(), tgt_all[i : i + 1]).item())
            probs = torch.softmax(logits.float(), dim=-1)
            conf, pred = probs.max(dim=-1)
            confs.append(float(conf.item()))
            corrs.append(int(pred.item() == int(tgt_all[i].item())))
            ces.append(ce)
            cos = float(F.cosine_similarity(r_vec.float(), zt_all[i : i + 1].float()).item())
            cos_sims.append(cos)

        dt_ms = (time.perf_counter() - t0) * 1000.0
        rows.append(
            {
                "ode_steps": n_steps,
                "acc": round(sum(corrs) / max(n, 1), 4),
                "ce": round(sum(ces) / max(n, 1), 4),
                "ece": round(compute_ece(confs, corrs), 4),
                "cos_to_cot_target": round(sum(cos_sims) / max(n, 1), 4),
                "latency_ms": round(dt_ms, 2),
            }
        )
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="CoT -> Latent Flow Matching pipeline")
    parser.add_argument("--config", default=None, help="Optional YAML config")
    parser.add_argument("--backbone", default=None, help="Override backbone (tiny, Qwen3-0.6B)")
    parser.add_argument("--task", choices=("multihop", "gsm8k"), default="multihop")
    parser.add_argument("--difficulty", type=int, default=4)
    parser.add_argument("--train-samples", type=int, default=64)
    parser.add_argument("--eval-samples", type=int, default=32)
    parser.add_argument("--stage-a-steps", type=int, default=150)
    parser.add_argument("--stage-b-steps", type=int, default=40)
    parser.add_argument("--steps", default="0,1,2,4,8", help="ODE step sweep")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-path", default=None, help="Optional .pt cache for extracted pairs")
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args(argv)

    if args.config:
        cfg = load_config(args.config)
        b_cfg, m_cfg = cfg.backbone, cfg.method
    else:
        b_cfg = BackboneConfig(name="Qwen/Qwen3-0.6B", freeze_backbone=True, use_lora=False)
        m_cfg = MethodConfig(name="flow", steps=4)

    if args.backbone is not None:
        b_cfg.name = args.backbone
    b_cfg.freeze_backbone = True
    b_cfg.use_lora = False

    torch.manual_seed(args.seed)
    device = pick_device()
    backbone = SplitBackbone.from_config(b_cfg, device=device)
    tokenizer = None
    if not backbone.is_tiny:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(b_cfg.name)

    train_samples = build_task_samples(
        args.task, args.train_samples, difficulty=args.difficulty, seed=args.seed, split="train"
    )
    eval_samples = build_task_samples(
        args.task,
        args.eval_samples,
        difficulty=args.difficulty,
        seed=args.seed + 1000,
        split="test",
    )

    if args.cache_path and Path(args.cache_path).exists():
        cached = torch.load(args.cache_path, weights_only=False)
        train_data, eval_data = cached["train"], cached["eval"]
    else:
        train_data = extract_cot_latent_pairs(
            backbone, tokenizer, train_samples, max_len=256, device=device
        )
        eval_data = extract_cot_latent_pairs(
            backbone, tokenizer, eval_samples, max_len=256, device=device
        )
        if args.cache_path:
            Path(args.cache_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"train": train_data, "eval": eval_data}, args.cache_path)

    flow = LatentFlowMatchingModule(backbone.hidden_size, m_cfg).to(device)
    if not backbone.is_tiny:
        flow = flow.to(dtype=next(backbone.parameters()).dtype)

    train_stats = train_flow_distill(
        backbone,
        flow,
        train_data,
        device=device,
        stage_a_steps=args.stage_a_steps,
        stage_b_steps=args.stage_b_steps,
    )
    step_grid = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    sweep = eval_flow_sweep(backbone, flow, eval_data, step_grid=step_grid, device=device)

    print(
        f"[flow-distill] backbone={b_cfg.name} device={device} "
        f"eval_direct_acc={eval_data['direct_baseline_acc']:.4f} "
        f"eval_teacher_cot_acc={eval_data['teacher_cot_acc']:.4f}"
    )
    print(f"[flow-distill] train={train_stats}")
    for row in sweep:
        print(
            f"  N={row['ode_steps']:2d} | acc={row['acc']:.4f} ce={row['ce']:.4f} "
            f"ece={row['ece']:.4f} cos={row['cos_to_cot_target']:.4f} ({row['latency_ms']:.1f}ms)"
        )

    out = save_run_metrics(
        args.output_dir,
        f"flow-distill-{args.task}",
        {
            "pipeline": "flow_distill",
            "backbone": b_cfg.name,
            "device": str(device),
            "task": args.task,
            "difficulty": args.difficulty,
            "train_samples": args.train_samples,
            "eval_samples": args.eval_samples,
            "eval_direct_baseline_acc": eval_data["direct_baseline_acc"],
            "eval_teacher_cot_acc": eval_data["teacher_cot_acc"],
            "train_stats": train_stats,
            "sweep": sweep,
        },
    )
    print(f"Saved metrics -> {out}")
