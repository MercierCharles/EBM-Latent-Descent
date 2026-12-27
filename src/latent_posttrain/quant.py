from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig

# Standard AutoAWQ GEMM pack order: 8x 4-bit nibbles packed inside each int32 word.
_AWQ_SHIFTS = (0, 16, 4, 20, 8, 24, 12, 28)


def unpack_awq_int4(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
    shifts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-PyTorch AutoAWQ GEMM INT4 dequantization -> `(out_features, in_features)` weight.

    Works on ANY PyTorch device (ROCm, CUDA, MPS, CPU) with zero external kernel dependencies.
    """
    if shifts is None:
        shifts = torch.tensor(_AWQ_SHIFTS, device=qweight.device, dtype=torch.int32)

    # Unpack qweight: (in_f, out_f // 8) -> (in_f, out_f)
    w_int = ((qweight.unsqueeze(-1) >> shifts) & 0xF).reshape(qweight.shape[0], -1)
    # Unpack qzeros: (in_f // g, out_f // 8) -> (in_f // g, out_f)
    z_int = ((qzeros.unsqueeze(-1) >> shifts) & 0xF).reshape(qzeros.shape[0], -1)

    in_f, out_f = w_int.shape
    w_grp = w_int.reshape(in_f // group_size, group_size, out_f).to(dtype=out_dtype)
    z_grp = z_int.unsqueeze(1).to(dtype=out_dtype)  # (in_f // g, 1, out_f)
    s_grp = scales.to(dtype=out_dtype).unsqueeze(1)  # (in_f // g, 1, out_f)

    # Dequantized (in_f, out_f) -> transpose to PyTorch nn.Linear layout (out_f, in_f)
    w_deq = (w_grp - z_grp) * s_grp
    return w_deq.reshape(in_f, out_f).t().contiguous()


class AWQLinear(nn.Module):
    """Memory-efficient INT4 AutoAWQ linear layer with on-the-fly bf16 dequantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        group_size: int = 128,
        has_bias: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.out_dtype = dtype
        self.register_buffer(
            "qweight", torch.zeros((in_features, out_features // 8), dtype=torch.int32)
        )
        self.register_buffer(
            "qzeros",
            torch.zeros((in_features // group_size, out_features // 8), dtype=torch.int32),
        )
        self.register_buffer(
            "scales", torch.ones((in_features // group_size, out_features), dtype=dtype)
        )
        self.register_buffer(
            "_shifts", torch.tensor(_AWQ_SHIFTS, dtype=torch.int32), persistent=False
        )
        if has_bias:
            self.register_buffer("bias", torch.zeros((out_features,), dtype=dtype))
        else:
            self.bias = None

    @torch.no_grad()
    def dequantize_weight(self) -> torch.Tensor:
        return unpack_awq_int4(
            self.qweight,
            self.qzeros,
            self.scales,
            group_size=self.group_size,
            out_dtype=self.out_dtype,
            shifts=self._shifts,
        )

    def to_dense_linear(self) -> nn.Linear:
        lin = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.bias is not None,
            device=self.qweight.device,
            dtype=self.out_dtype,
        )
        with torch.no_grad():
            lin.weight.copy_(self.dequantize_weight())
            if self.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.bias)
        return lin

    def to_fp8_linear(self) -> FP8CachedLinear:
        """Dequantize INT4 AWQ once into per-row scaled `float8_e4m3fn` (~30x faster on ROCm)."""
        with torch.no_grad():
            w = self.dequantize_weight()
            return FP8CachedLinear.from_dense(w, self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight()
        bias = None if self.bias is None else self.bias.to(dtype=x.dtype)
        return F.linear(x, w.to(dtype=x.dtype), bias)


class FP8CachedLinear(nn.Module):
    """Frozen 1-byte/param per-row-scaled `float8_e4m3fn` linear (fast ROCm/CUDA inference)."""

    def __init__(
        self,
        weight_fp8: torch.Tensor,
        row_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("weight_fp8", weight_fp8.contiguous())
        self.register_buffer("row_scale", row_scale.contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_dense(cls, weight: torch.Tensor, bias: torch.Tensor | None = None) -> FP8CachedLinear:
        fp8_max = 448.0
        row_scale = (weight.float().abs().amax(dim=-1) / fp8_max).clamp(min=1e-8)
        w_scaled = weight.float() / row_scale.unsqueeze(-1)
        w_fp8 = w_scaled.clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
        return cls(w_fp8, row_scale.to(dtype=weight.dtype), bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight_fp8.to(dtype=x.dtype))
        y = y * self.row_scale.to(dtype=x.dtype)
        if self.bias is not None:
            y = y + self.bias.to(dtype=x.dtype)
        return y


def _replace_linear_with_awq(
    module: nn.Module,
    *,
    group_size: int,
    skip_names: set[str],
    prefix: str = "",
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear) and name not in skip_names:
            if child.in_features % group_size == 0 and child.out_features % 8 == 0:
                setattr(
                    module,
                    name,
                    AWQLinear(
                        child.in_features,
                        child.out_features,
                        group_size=group_size,
                        has_bias=child.bias is not None,
                        dtype=dtype,
                    ),
                )
        else:
            _replace_linear_with_awq(
                child, group_size=group_size, skip_names=skip_names, prefix=full, dtype=dtype
            )


def load_awq_split_backbone(
    model_id_or_dir: str,
    *,
    device: torch.device | str = "cuda",
    coda_layers: int = 6,
    dequantize_coda: bool = True,
    fp8_cache: bool = False,
    dtype: torch.dtype = torch.bfloat16,
) -> SplitBackbone:
    """Load an AutoAWQ INT4 checkpoint directly into a frozen SplitBackbone (pure PyTorch!).

    Keeps the frozen Prelude+Core layers packed in INT4 (`~4x` VRAM reduction — `Qwen3-8B-AWQ`
    fits in ~6 GB VRAM on a 16 GB GPU!) and optionally dequantizes only the last `coda_layers`
    into dense `bf16` `nn.Linear` so LoRA/EBM modules clone and adapt them natively.
    """
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM

    path = Path(model_id_or_dir)
    if not path.is_dir():
        path = Path(snapshot_download(model_id_or_dir))

    raw_cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
    q_cfg = raw_cfg.get("quantization_config", {})
    group_size = int(q_cfg.get("group_size", 128))
    skip_names = set(q_cfg.get("modules_to_not_convert") or []) | {"lm_head"}

    # Build meta architecture cleanly without triggering autoawq import!
    hf_cfg = AutoConfig.from_pretrained(str(path))
    if hasattr(hf_cfg, "quantization_config"):
        delattr(hf_cfg, "quantization_config")
    hf_cfg._attn_implementation = "sdpa"

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(hf_cfg, dtype=dtype)

    # Materialize AWQLinear shells on CPU, then stream all safetensors directly into state_dict
    model.to_empty(device="cpu")
    _replace_linear_with_awq(model, group_size=group_size, skip_names=skip_names, dtype=dtype)

    # Rebuild rotary buffers after to_empty(meta -> cpu)
    if hasattr(model.model, "rotary_emb"):
        rot = model.model.rotary_emb
        rot.__init__(config=hf_cfg)

    state_map = dict(model.named_parameters()) | dict(model.named_buffers())
    st_files = sorted(path.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {path}")
    for st_file in st_files:
        with safe_open(str(st_file), framework="pt", device="cpu") as f:
            for key in f.keys():  # noqa: SIM118
                if key in state_map:
                    tgt = state_map[key]
                    src = f.get_tensor(key)
                    with torch.no_grad():
                        tgt.copy_(src.to(dtype=tgt.dtype))

    # Optionally dequantize ONLY the last `coda_layers` to dense bf16 so LoRA/EBM clones natively
    layers = list(model.model.layers)
    n_layers = len(layers)
    p_end = max(2, min(6, (n_layers - coda_layers) // 4))
    c_end = n_layers - coda_layers

    if dequantize_coda:
        for layer in layers[c_end:]:
            for _parent_name, parent in list(layer.named_modules()):
                for cname, child in list(parent.named_children()):
                    if isinstance(child, AWQLinear):
                        setattr(parent, cname, child.to_dense_linear())

    if fp8_cache:
        for layer in layers[:c_end]:
            layer.to(device)
            for _parent_name, parent in list(layer.named_modules()):
                for cname, child in list(parent.named_children()):
                    if isinstance(child, AWQLinear):
                        setattr(parent, cname, child.to_fp8_linear())

    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)
    model.eval()

    cfg = BackboneConfig(
        name=model_id_or_dir,
        prelude_layers=p_end,
        core_layers=c_end - p_end,
        freeze_backbone=True,
    )
    return SplitBackbone(
        cfg,
        is_tiny=False,
        hidden_size=int(hf_cfg.hidden_size),
        vocab_size=int(hf_cfg.vocab_size),
        embed_tokens=model.model.embed_tokens,
        prelude=nn.ModuleList(layers[:p_end]),
        core=nn.ModuleList(layers[p_end:c_end]),
        coda=nn.ModuleList(layers[c_end:]),
        final_norm=model.model.norm,
        lm_head=model.lm_head,
        rotary_emb=getattr(model.model, "rotary_emb", None),
        hf_model=model,
    )


@torch.no_grad()
def fake_quantize_weight_group(
    weight: torch.Tensor, *, bits: int = 4, group_size: int = 128
) -> torch.Tensor:
    """Exact asymmetric group-wise W{bits}A16 weight-only quantization for ablations."""
    out_f, in_f = weight.shape
    if in_f % group_size != 0:
        return weight
    w = weight.float().reshape(out_f, in_f // group_size, group_size)
    q_max = float((1 << bits) - 1)
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / q_max).clamp(min=1e-8)
    zero = torch.round(-w_min / scale).clamp(0.0, q_max)
    q = torch.round(w / scale + zero).clamp(0.0, q_max)
    w_hat = (q - zero) * scale
    return w_hat.reshape(out_f, in_f).to(dtype=weight.dtype)


@torch.no_grad()
def quantize_backbone_weights_inplace(
    backbone: SplitBackbone, *, bits: int = 4, group_size: int = 128
) -> int:
    """Apply group-wise W{bits}A16 quantization in-place to all frozen transformer Linear layers."""
    count = 0
    for stack in (backbone.prelude, backbone.core, backbone.coda):
        for mod in stack.modules():
            if isinstance(mod, nn.Linear):
                mod.weight.copy_(
                    fake_quantize_weight_group(mod.weight, bits=bits, group_size=group_size)
                )
                count += 1
    return count
