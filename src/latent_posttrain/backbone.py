from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from latent_posttrain.config import BackboneConfig


@dataclass
class ForwardOutput:
    logits: torch.Tensor
    prelude_h: torch.Tensor
    refined_h: torch.Tensor
    aux_loss: torch.Tensor
    diagnostics: dict[str, float]


class TinyDecoderLayer(nn.Module):
    """Lightweight causal Transformer block for <2s CPU tests without HF downloads."""

    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)
        self.norm2 = nn.RMSNorm(hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[1]
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class SplitBackbone(nn.Module):
    """Unified Prelude -> Core -> Coda wrapper for Tiny or HuggingFace CausalLMs."""

    def __init__(
        self,
        cfg: BackboneConfig,
        *,
        is_tiny: bool,
        hidden_size: int,
        vocab_size: int,
        embed_tokens: nn.Module,
        prelude: nn.ModuleList,
        core: nn.ModuleList,
        coda: nn.ModuleList,
        final_norm: nn.Module,
        lm_head: nn.Module,
        rotary_emb: nn.Module | None = None,
        hf_model: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.is_tiny = is_tiny
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size
        self.embed_tokens = embed_tokens
        self.prelude = prelude
        self.core = core
        self.coda = coda
        self.final_norm = final_norm
        self.lm_head = lm_head
        self.rotary_emb = rotary_emb
        self._hf_model = hf_model

    @classmethod
    def from_config(cls, cfg: BackboneConfig, device: torch.device | str = "cpu") -> SplitBackbone:
        if cfg.name == "tiny":
            return cls._build_tiny(cfg).to(device)
        return cls._build_hf(cfg, device=device)

    @classmethod
    def _build_tiny(cls, cfg: BackboneConfig) -> SplitBackbone:
        n_layers = cfg.tiny_num_layers
        p_end = min(cfg.prelude_layers, max(1, n_layers // 3))
        c_end = min(p_end + cfg.core_layers, max(p_end + 1, n_layers - 1))
        layers = [
            TinyDecoderLayer(cfg.tiny_hidden_size, cfg.tiny_num_heads) for _ in range(n_layers)
        ]
        backbone = cls(
            cfg,
            is_tiny=True,
            hidden_size=cfg.tiny_hidden_size,
            vocab_size=cfg.tiny_vocab_size,
            embed_tokens=nn.Embedding(cfg.tiny_vocab_size, cfg.tiny_hidden_size),
            prelude=nn.ModuleList(layers[:p_end]),
            core=nn.ModuleList(layers[p_end:c_end]),
            coda=nn.ModuleList(layers[c_end:]),
            final_norm=nn.RMSNorm(cfg.tiny_hidden_size),
            lm_head=nn.Linear(cfg.tiny_hidden_size, cfg.tiny_vocab_size, bias=False),
        )
        if cfg.freeze_backbone:
            backbone.freeze_all()
        return backbone

    @classmethod
    def _build_hf(cls, cfg: BackboneConfig, device: torch.device | str) -> SplitBackbone:
        from transformers import AutoModelForCausalLM

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map.get(cfg.dtype, torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.name,
            dtype=torch_dtype,
            attn_implementation=cfg.attn_implementation,
        ).to(device)

        if cfg.freeze_backbone:
            for p in model.parameters():
                p.requires_grad_(False)

        if cfg.use_lora:
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=cfg.lora_rank,
                lora_alpha=cfg.lora_alpha,
                target_modules=cfg.lora_targets,
                bias="none",
            )
            model = get_peft_model(model, lora_cfg)

        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        inner = base.model  # Qwen2 / Qwen3 / Llama standard structure
        layers = list(inner.layers)
        n_layers = len(layers)
        if cfg.prelude_layers <= 0 or cfg.core_layers <= 0:
            coda_layers = 6 if n_layers >= 16 else max(2, n_layers // 4)
            p_end = max(2, min(6, (n_layers - coda_layers) // 4))
            c_end = n_layers - coda_layers
        else:
            p_end = cfg.prelude_layers
            c_end = p_end + cfg.core_layers
        if not (0 < p_end < c_end < n_layers):
            raise ValueError(
                f"Invalid layer split for {n_layers} layers: "
                f"prelude={p_end}, core={c_end - p_end}"
            )

        return cls(
            cfg,
            is_tiny=False,
            hidden_size=int(base.config.hidden_size),
            vocab_size=int(base.config.vocab_size),
            embed_tokens=inner.embed_tokens,
            prelude=nn.ModuleList(layers[:p_end]),
            core=nn.ModuleList(layers[p_end:c_end]),
            coda=nn.ModuleList(layers[c_end:]),
            final_norm=inner.norm,
            lm_head=base.lm_head,
            rotary_emb=getattr(inner, "rotary_emb", None),
            hf_model=model,
        )

    def freeze_all(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)

    def offload_prefix_to_cpu(self) -> None:
        """Offload frozen prelude + core to CPU after prompt encoding (respects tied lm_head)."""
        emb_w = getattr(self.embed_tokens, "weight", None)
        head_w = getattr(self.lm_head, "weight", None)
        is_tied = (
            emb_w is not None and head_w is not None and emb_w.data_ptr() == head_w.data_ptr()
        )
        if not is_tied:
            self.embed_tokens.to("cpu")
        self.prelude.to("cpu")
        self.core.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def restore_prefix(self, device: torch.device | str) -> None:
        """Restore frozen embed + prelude + core back to GPU for prompt encoding."""
        self.embed_tokens.to(device)
        self.prelude.to(device)
        self.core.to(device)

    def _hf_layer_kwargs(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        batch, seq_len, _ = hidden_states.shape
        if attention_mask is None:
            pos_ids = (
                torch.arange(seq_len, device=hidden_states.device)
                .unsqueeze(0)
                .expand(batch, -1)
            )
            kwargs: dict[str, Any] = {"position_ids": pos_ids}
        else:
            # Supports left- or right-padded 2D mask (1=valid, 0=pad).
            mask_long = attention_mask.to(device=hidden_states.device, dtype=torch.long)
            pos_ids = (mask_long.cumsum(dim=-1) - 1).clamp(min=0)
            causal = torch.triu(
                torch.ones(seq_len, seq_len, device=hidden_states.device, dtype=torch.bool),
                diagonal=1,
            )
            key_pad = (mask_long == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, S)
            blocked = causal.unsqueeze(0).unsqueeze(0) | key_pad  # (B, 1, S, S)
            # Keep diagonal unmasked for padded query rows so softmax never yields NaN.
            eye = torch.eye(seq_len, device=hidden_states.device, dtype=torch.bool).unsqueeze(
                0
            ).unsqueeze(0)
            blocked = blocked & ~eye
            min_val = torch.finfo(hidden_states.dtype).min
            attn_4d = torch.zeros(
                (batch, 1, seq_len, seq_len),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            ).masked_fill(blocked, min_val)
            kwargs = {"position_ids": pos_ids, "attention_mask": attn_4d}

        if self.rotary_emb is not None:
            kwargs["position_embeddings"] = self.rotary_emb(hidden_states, pos_ids)
        return kwargs

    def _run_layers(
        self,
        layers: nn.ModuleList,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.is_tiny:
            for layer in layers:
                x = layer(x)
            return x
        kwargs = self._hf_layer_kwargs(x, attention_mask=attention_mask)
        for layer in layers:
            out = layer(x, **kwargs)
            x = out[0] if isinstance(out, tuple) else out
        return x

    def run_prelude(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        return self._run_layers(self.prelude, x, attention_mask=attention_mask)

    def run_core(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._run_layers(self.core, hidden_states, attention_mask=attention_mask)

    def run_coda_hidden(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        """Run Coda transformer layers and return pre-`final_norm` hidden states."""
        h = self._run_layers(self.coda, hidden_states, attention_mask=attention_mask)
        return h[:, -1:, :] if last_token_only else h

    def decode_coda_hidden(self, coda_hidden: torch.Tensor) -> torch.Tensor:
        """Apply frozen `final_norm` + `lm_head` to post-Coda hidden states."""
        return self.lm_head(self.final_norm(coda_hidden))

    def run_coda(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        h = self.run_coda_hidden(
            hidden_states, attention_mask=attention_mask, last_token_only=last_token_only
        )
        return self.decode_coda_hidden(h)

    def forward_with_module(
        self,
        input_ids: torch.Tensor,
        latent_module: nn.Module,
        *,
        steps: int | None = None,
        **method_kwargs: Any,
    ) -> ForwardOutput:
        prelude_h = self.run_prelude(input_ids)
        core_fn: Callable[[torch.Tensor], torch.Tensor] = self.run_core
        out = latent_module(prelude_h, core_fn, steps=steps, **method_kwargs)
        logits = self.run_coda(out.hidden_states)
        return ForwardOutput(
            logits=logits,
            prelude_h=prelude_h,
            refined_h=out.hidden_states,
            aux_loss=out.aux_loss,
            diagnostics=out.diagnostics,
        )
