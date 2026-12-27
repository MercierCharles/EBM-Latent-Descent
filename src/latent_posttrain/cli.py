from __future__ import annotations

import argparse
import random
import time
from typing import Any

import torch
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, ExperimentConfig, MethodConfig, load_config
from latent_posttrain.eval.metrics import save_run_metrics, token_accuracy_and_confidence
from latent_posttrain.methods import METHOD_NAMES, LatentJEPAModule, build_method
from latent_posttrain.tasks.multihop import generate_multihop_dataset


def _pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _encode_byte_batch(
    texts: list[str], answers: list[str], *, vocab_size: int, max_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-dependency byte tokenizer for TinyBackbone smoke tests."""
    seqs: list[list[int]] = []
    label_seqs: list[list[int]] = []
    for prompt, ans in zip(texts, answers, strict=True):
        p_ids = [b % vocab_size for b in prompt.encode()]
        a_ids = [b % vocab_size for b in f" {ans}\n".encode()]
        full = (p_ids + a_ids)[-max_len:]
        prompt_len = max(0, len(full) - len(a_ids))
        labels = [-100] * prompt_len + full[prompt_len:]
        seqs.append(full)
        label_seqs.append(labels)

    pad_len = max(len(s) for s in seqs)
    input_ids = torch.zeros((len(seqs), pad_len), dtype=torch.long, device=device)
    labels_t = torch.full((len(seqs), pad_len), -100, dtype=torch.long, device=device)
    for i, (s, lbl) in enumerate(zip(seqs, label_seqs, strict=True)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        labels_t[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long, device=device)
    return input_ids, labels_t


def _encode_hf_batch(
    tokenizer: Any,
    texts: list[str],
    answers: list[str],
    *,
    max_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    seqs: list[list[int]] = []
    label_seqs: list[list[int]] = []
    for prompt, ans in zip(texts, answers, strict=True):
        p_ids = tokenizer.encode(prompt, add_special_tokens=True)
        a_ids = tokenizer.encode(f" {ans}", add_special_tokens=False)
        full = (p_ids + a_ids)[-max_len:]
        prompt_len = max(0, len(full) - len(a_ids))
        labels = [-100] * prompt_len + full[prompt_len:]
        seqs.append(full)
        label_seqs.append(labels)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    pad_len = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), pad_len), pad_id, dtype=torch.long, device=device)
    labels_t = torch.full((len(seqs), pad_len), -100, dtype=torch.long, device=device)
    for i, (s, lbl) in enumerate(zip(seqs, label_seqs, strict=True)):
        input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        labels_t[i, : len(lbl)] = torch.tensor(lbl, dtype=torch.long, device=device)
    return input_ids, labels_t


def _lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def run_smoke(methods: list[str]) -> None:
    """Fast <5s smoke test verifying forward, loss, backward, and eval across methods."""
    device = torch.device("cpu")
    torch.manual_seed(42)
    b_cfg = BackboneConfig(name="tiny", freeze_backbone=True)
    backbone = SplitBackbone.from_config(b_cfg, device=device)
    examples = generate_multihop_dataset(num_samples=4, difficulty=3, seed=42)
    input_ids, labels = _encode_byte_batch(
        [e.prompt for e in examples],
        [e.answer for e in examples],
        vocab_size=backbone.vocab_size,
        max_len=128,
        device=device,
    )

    for name in methods:
        m_cfg = MethodConfig(name=name, steps=3)
        module = build_method(backbone.hidden_size, m_cfg).to(device)
        module.train()
        out = backbone.forward_with_module(input_ids, module, steps=3)
        loss = _lm_loss(out.logits, labels) + out.aux_loss
        assert torch.isfinite(loss), f"{name}: non-finite loss"
        trainable = [p for p in module.parameters() if p.requires_grad]
        if trainable:
            loss.backward()
            if isinstance(module, LatentJEPAModule):
                module.update_ema()
        module.eval()
        with torch.no_grad():
            eval_out = backbone.forward_with_module(input_ids, module, steps=3)
            acc, conf, ece = token_accuracy_and_confidence(eval_out.logits, labels)
        print(
            f"[smoke] {name:8s} | loss={float(loss.detach()):.4f} | "
            f"acc={acc:.3f} conf={conf:.3f} ece={ece:.3f} | diag={eval_out.diagnostics}"
        )


def smoke_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Smoke-test latent post-training architectures.")
    parser.add_argument("--method", choices=METHOD_NAMES, default="loop")
    parser.add_argument("--all", action="store_true", help="Smoke-test all 5 methods.")
    args = parser.parse_args(argv)
    targets = list(METHOD_NAMES) if args.all else [args.method]
    run_smoke(targets)


def train_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Post-train a latent module on a split LLM.")
    parser.add_argument("--config", required=True, help="Path to YAML config in configs/")
    parser.add_argument("--backbone", default=None, help="Override backbone name (e.g. tiny)")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max training steps")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    args = parser.parse_args(argv)

    cfg: ExperimentConfig = load_config(args.config)
    if args.backbone is not None:
        cfg.backbone.name = args.backbone
    if args.max_steps is not None:
        cfg.train.max_steps = args.max_steps
    if args.seed is not None:
        cfg.train.seed = args.seed

    random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    device = _pick_device()

    backbone = SplitBackbone.from_config(cfg.backbone, device=device)
    module = build_method(backbone.hidden_size, cfg.method).to(device)
    if not backbone.is_tiny:
        # Match module dtype with HF backbone (e.g. bfloat16 on RX 7900 GRE).
        p0 = next(backbone.parameters())
        module = module.to(dtype=p0.dtype)

    tokenizer = None
    if not backbone.is_tiny:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.backbone.name)

    examples = generate_multihop_dataset(
        num_samples=cfg.train.num_samples,
        difficulty=cfg.train.difficulty,
        seed=cfg.train.seed,
    )

    params = [p for p in list(backbone.parameters()) + list(module.parameters()) if p.requires_grad]
    optimizer = (
        torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        if params
        else None
    )

    t0 = time.perf_counter()
    last_loss = 0.0
    last_diag: dict[str, float] = {}
    module.train()

    for step in range(1, cfg.train.max_steps + 1):
        batch = random.choices(examples, k=cfg.train.batch_size)
        prompts = [e.prompt for e in batch]
        answers = [e.answer for e in batch]
        if backbone.is_tiny:
            input_ids, labels = _encode_byte_batch(
                prompts,
                answers,
                vocab_size=backbone.vocab_size,
                max_len=cfg.train.seq_len,
                device=device,
            )
        else:
            input_ids, labels = _encode_hf_batch(
                tokenizer, prompts, answers, max_len=cfg.train.seq_len, device=device
            )

        backbone_trainable = any(p.requires_grad for p in backbone.parameters())
        min_loop_steps = 1 if backbone_trainable else 2
        loop_steps = (
            random.randint(min_loop_steps, max(min_loop_steps, cfg.method.loop_train_max_steps))
            if cfg.method.name == "loop"
            else cfg.method.steps
        )
        out = backbone.forward_with_module(input_ids, module, steps=loop_steps)
        loss = _lm_loss(out.logits, labels) + out.aux_loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}: {loss.item()}")

        if optimizer is not None and loss.requires_grad:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.train.max_grad_norm)
            optimizer.step()
            if isinstance(module, LatentJEPAModule):
                module.update_ema()

        last_loss = float(loss.detach())
        last_diag = out.diagnostics
        if step == 1 or step % cfg.train.log_every == 0 or step == cfg.train.max_steps:
            print(
                f"[train:{cfg.method.name}] step={step}/{cfg.train.max_steps} "
                f"loss={last_loss:.4f} diag={last_diag}"
            )

    elapsed = time.perf_counter() - t0
    metrics_path = save_run_metrics(
        cfg.train.output_dir,
        cfg.exp_name,
        {
            "mode": "train",
            "method": cfg.method.name,
            "backbone": cfg.backbone.name,
            "device": str(device),
            "seed": cfg.train.seed,
            "steps": cfg.train.max_steps,
            "final_loss": last_loss,
            "elapsed_sec": round(elapsed, 2),
            "diagnostics": last_diag,
        },
    )
    print(f"Saved metrics -> {metrics_path}")


def eval_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Sweep test-time compute steps across methods.")
    parser.add_argument("--config", required=True, help="Path to YAML config in configs/")
    parser.add_argument("--backbone", default=None, help="Override backbone name (e.g. tiny)")
    parser.add_argument("--steps", default="1,2,4,8", help="Comma-separated test-time step counts")
    parser.add_argument("--num-samples", type=int, default=32)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    if args.backbone is not None:
        cfg.backbone.name = args.backbone

    device = _pick_device()
    backbone = SplitBackbone.from_config(cfg.backbone, device=device)
    module = build_method(backbone.hidden_size, cfg.method).to(device)
    if not backbone.is_tiny:
        p0 = next(backbone.parameters())
        module = module.to(dtype=p0.dtype)
    module.eval()

    tokenizer = None
    if not backbone.is_tiny:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.backbone.name)

    examples = generate_multihop_dataset(
        num_samples=args.num_samples, difficulty=cfg.train.difficulty, seed=cfg.train.seed + 1
    )
    prompts = [e.prompt for e in examples]
    answers = [e.answer for e in examples]
    if backbone.is_tiny:
        input_ids, labels = _encode_byte_batch(
            prompts,
            answers,
            vocab_size=backbone.vocab_size,
            max_len=cfg.train.seq_len,
            device=device,
        )
    else:
        input_ids, labels = _encode_hf_batch(
            tokenizer, prompts, answers, max_len=cfg.train.seq_len, device=device
        )

    step_grid = [int(s.strip()) for s in args.steps.split(",") if s.strip()]
    results: list[dict[str, Any]] = []

    with torch.no_grad():
        for s in step_grid:
            t0 = time.perf_counter()
            out = backbone.forward_with_module(input_ids, module, steps=s)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            acc, conf, ece = token_accuracy_and_confidence(out.logits, labels)
            row = {
                "steps": s,
                "token_acc": round(acc, 4),
                "mean_conf": round(conf, 4),
                "ece": round(ece, 4),
                "latency_ms": round(dt_ms, 2),
                "diagnostics": out.diagnostics,
            }
            results.append(row)
            print(
                f"[eval:{cfg.method.name}] steps={s} acc={acc:.4f} "
                f"ece={ece:.4f} latency={dt_ms:.1f}ms"
            )

    metrics_path = save_run_metrics(
        cfg.train.output_dir,
        f"{cfg.exp_name}-eval",
        {
            "mode": "eval_sweep",
            "method": cfg.method.name,
            "backbone": cfg.backbone.name,
            "device": str(device),
            "difficulty": cfg.train.difficulty,
            "results": results,
        },
    )
    print(f"Saved eval sweep -> {metrics_path}")
