from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BackboneConfig:
    """Pretrained backbone and Prelude / Core / Coda split."""

    name: str = "Qwen/Qwen3-0.6B"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    prelude_layers: int = 6
    core_layers: int = 12
    # Remaining layers become the Coda automatically.
    freeze_backbone: bool = True
    use_lora: bool = False
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_targets: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    # Tiny backbone dimensions when name == "tiny" (fast CPU smoke/unit tests).
    tiny_vocab_size: int = 256
    tiny_hidden_size: int = 64
    tiny_num_layers: int = 6
    tiny_num_heads: int = 4


@dataclass
class MethodConfig:
    """Configuration for the plugged-in latent module."""

    name: str = "baseline"  # baseline | ebm | flow | jepa | loop
    steps: int = 4
    # EBM
    ebm_hidden_mult: int = 2
    ebm_step_size: float = 0.1
    ebm_epsilon: float = 1.0
    ebm_margin: float = 1.0
    ebm_use_cross_attn: bool = True
    ebm_d_model: int = 512
    ebm_num_heads: int = 8
    ebm_ctx_layers: int = 2
    ebm_score_layers: int = 2
    ebm_dropout: float = 0.0
    # Flow Matching
    flow_hidden_mult: int = 2
    flow_noise_std: float = 0.5
    # JEPA
    jepa_ema_decay: float = 0.996
    jepa_vicreg_var_weight: float = 1.0
    jepa_vicreg_cov_weight: float = 0.1
    # Token-Selective Loop
    loop_top_k_ratio: float = 0.25
    loop_use_input_injection: bool = True
    loop_bptt_steps: int = 2
    loop_train_max_steps: int = 4


@dataclass
class TrainConfig:
    """Post-training hyperparameters."""

    task: str = "multihop"  # multihop | gsm8k
    seed: int = 42
    max_steps: int = 50
    batch_size: int = 4
    grad_accum: int = 1
    lr: float = 2e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    seq_len: int = 256
    difficulty: int = 4
    num_samples: int = 256
    log_every: int = 10
    output_dir: str = "runs"


@dataclass
class ExperimentConfig:
    exp_name: str = "exp-baseline"
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    method: MethodConfig = field(default_factory=MethodConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _merge_dataclass(cls: type[Any], raw: dict[str, Any] | None) -> Any:
    if not raw:
        return cls()
    valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
    return cls(**valid)


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    return ExperimentConfig(
        exp_name=data.get("exp_name", Path(path).stem),
        backbone=_merge_dataclass(BackboneConfig, data.get("backbone")),
        method=_merge_dataclass(MethodConfig, data.get("method")),
        train=_merge_dataclass(TrainConfig, data.get("train")),
    )
