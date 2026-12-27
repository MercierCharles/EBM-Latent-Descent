from __future__ import annotations

import copy
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.methods.ebm_pretrained import _inject_lora


class RecurrentLatentLogicEBM(nn.Module):
    """Recurrent Energy-Guided Latent Reasoning Module on a frozen LLM backbone.

    Unlike static 1-shot context encoders (`T=1`, which run out of sequential depth on
    Order-3 modular parity `d2` and multi-step deduction), this module appends `M`
    continuous latent thought registers `Z_t` to the frozen Layer-22 prompt `ctx_seq`
    and iterates a weight-shared stack of cloned pretrained LLM layers for `T` steps:

        Y_t = PretrainedBlock([ctx_seq, Z_{t-1}])[:, S:]
        Z_t = RMSLock(Z_{t-1} + gate_t * (Y_t - Z_{t-1}))

    Properties:
    - Effective sequential reasoning depth scales linearly with test-time compute `T`
      (`num_layers * T`), while keeping the LLM backbone 100% frozen and generating ZERO CoT.
    - Thought registers attend bidirectionally to each other across steps `t-1 -> t` and
      causally to the intact prompt `ctx_seq` (preserving full cross-clause variable binding).
    - Defines a scalar Fixed-Point Equilibrium + Verification Energy at every step `t`:
          E(x, Z_t) = 0.5 * mean(((Y_t - Z_{t-1}) / s)^2) + softplus(E_verify(Z_t / s))
      enabling energy-based adaptive halting (`argmin_t E_t`) and confidence routing.
    """

    def __init__(
        self,
        backbone: SplitBackbone,
        *,
        num_layers: int = 4,
        num_thoughts: int = 6,
        use_lora: bool = False,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        dropout: float = 0.05,
        use_step_emb: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = backbone.hidden_size
        self.is_tiny = backbone.is_tiny
        self.num_thoughts = num_thoughts
        self.use_lora = use_lora
        self.use_step_emb = use_step_emb

        n_avail = len(backbone.coda)
        n_use = min(max(1, num_layers), n_avail)
        self.rec_layers = nn.ModuleList(
            [copy.deepcopy(backbone.coda[i]) for i in range(n_use)]
        )
        # Re-index cloned HF attention layers to 0..n_use-1 for compact DynamicCache reuse!
        for idx, layer in enumerate(self.rec_layers):
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "layer_idx"):
                attn.layer_idx = idx
        self.rec_norm = copy.deepcopy(backbone.final_norm)
        if use_lora and not backbone.is_tiny:
            _inject_lora(self.rec_layers, rank=lora_rank, alpha=lora_alpha)
            for p in self.rec_norm.parameters():
                p.requires_grad_(True)
        else:
            for p in list(self.rec_layers.parameters()) + list(self.rec_norm.parameters()):
                p.requires_grad_(True)

        self.register_buffer("h_rms_scale", torch.ones(()))

        # Learned continuous thought-slot initializations (added to h0 in normalized units).
        self.slot_init = nn.Parameter(torch.randn(1, num_thoughts, self.hidden_size) * 0.05)

        # Residual update gate (fp32): smoothly blends Z_{t-1} and Y_t.
        self.gate_proj = nn.Sequential(
            nn.RMSNorm(self.hidden_size * 2),
            nn.Linear(self.hidden_size * 2, self.hidden_size // 2),
            nn.SiLU(),
            nn.Linear(self.hidden_size // 2, self.hidden_size),
        )
        nn.init.zeros_(self.gate_proj[-1].weight)
        nn.init.zeros_(self.gate_proj[-1].bias)  # sigmoid(0) = 0.5 damped equilibrium update

        # Scalar verification energy head E_verify(Z_t / s) >= 0 (fp32).
        self.verify_head = nn.Sequential(
            nn.RMSNorm(self.hidden_size * 2),
            nn.Linear(self.hidden_size * 2, self.hidden_size // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size // 2, 1),
        )
        nn.init.zeros_(self.verify_head[-1].weight)
        nn.init.constant_(self.verify_head[-1].bias, -2.0)

        # Zero-init readout projection from final thought registers -> Layer-22 delta_h.
        self.readout_proj = nn.Sequential(
            nn.RMSNorm(self.hidden_size * 2),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        nn.init.zeros_(self.readout_proj[-1].weight)
        nn.init.zeros_(self.readout_proj[-1].bias)

        # Optional sinusoidal step-index embedding (zero-init, generalizes to arbitrary T).
        self.step_dim = 32
        self.step_proj: nn.Linear | None = None
        if use_step_emb:
            self.step_proj = nn.Linear(self.step_dim, self.hidden_size)
            nn.init.zeros_(self.step_proj.weight)
            nn.init.zeros_(self.step_proj.bias)

    def fp32_head_modules(self) -> list[nn.Module]:
        mods: list[nn.Module] = [self.gate_proj, self.verify_head, self.readout_proj]
        if self.step_proj is not None:
            mods.append(self.step_proj)
        return mods

    def _sinusoidal_step_vec(self, step_idx: int, device: torch.device) -> torch.Tensor:
        half = self.step_dim // 2
        freqs = torch.exp(
            -math.log(100.0) * torch.arange(half, device=device, dtype=torch.float32) / max(half, 1)
        )
        ang = float(step_idx) * freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # (step_dim,)

    def move_to_device(
        self, device: torch.device, rec_dtype: torch.dtype | None = None
    ) -> RecurrentLatentLogicEBM:
        self.to(device)
        if rec_dtype is not None and not self.is_tiny:
            self.rec_layers.to(dtype=rec_dtype)
            self.rec_norm.to(dtype=rec_dtype)
        for mod in self.fp32_head_modules():
            mod.to(dtype=torch.float32)
        self.slot_init.data = self.slot_init.data.to(device=device, dtype=torch.float32)
        self.h_rms_scale = self.h_rms_scale.to(device=device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def set_latent_scale(self, h_ref: torch.Tensor) -> float:
        rms = h_ref.detach().float().pow(2).mean().sqrt().clamp(min=1e-4)
        self.h_rms_scale.fill_(float(rms.item()))
        return float(self.h_rms_scale.item())

    def _build_joint_kwargs(
        self,
        backbone: SplitBackbone,
        joint_h: torch.Tensor,
        ctx_mask: torch.Tensor | None,
        ctx_len: int,
    ) -> dict[str, Any]:
        """Build HF kwargs: causal over prompt `ctx_seq`, bidirectional over `M` thought slots."""
        bsz, total_len, _ = joint_h.shape
        device = joint_h.device
        m_cnt = total_len - ctx_len

        if ctx_mask is None:
            full_mask = torch.ones((bsz, total_len), device=device, dtype=torch.long)
        else:
            ones_m = torch.ones((bsz, m_cnt), device=device, dtype=torch.long)
            full_mask = torch.cat([ctx_mask.to(device=device, dtype=torch.long), ones_m], dim=1)

        pos_ids = (full_mask.cumsum(dim=-1) - 1).clamp(min=0)
        causal = torch.triu(
            torch.ones(total_len, total_len, device=device, dtype=torch.bool), diagonal=1
        )
        # Allow all M thought registers to attend bidirectionally to each other!
        causal[ctx_len:, ctx_len:] = False
        key_pad = (full_mask == 0).unsqueeze(1).unsqueeze(2)
        blocked = causal.unsqueeze(0).unsqueeze(0) | key_pad
        eye = torch.eye(total_len, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        blocked = blocked & ~eye
        min_val = torch.finfo(joint_h.dtype).min
        attn_4d = torch.zeros(
            (bsz, 1, total_len, total_len), device=device, dtype=joint_h.dtype
        ).masked_fill(blocked, min_val)

        kwargs: dict[str, Any] = {"position_ids": pos_ids, "attention_mask": attn_4d}
        if backbone.rotary_emb is not None:
            kwargs["position_embeddings"] = backbone.rotary_emb(joint_h, pos_ids)
        return kwargs

    def _prefill_ctx_kv(
        self,
        backbone: SplitBackbone,
        ctx_seq: torch.Tensor,
        ctx_mask: torch.Tensor | None,
    ) -> dict[str, Any]:
        """Prefill frozen prompt `ctx_seq` ONCE into a KV cache (`5x-13x` speedup over T steps!).

        Because prompt tokens are strictly causal and never attend to thought tokens `Z_t`,
        their per-layer Keys/Values are bit-for-bit invariant across steps `t = 1..T`.
        """
        from transformers.cache_utils import DynamicCache

        rec_dtype = next(self.rec_layers.parameters()).dtype
        bsz, ctx_len, _ = ctx_seq.shape
        device = ctx_seq.device
        m_cnt = self.num_thoughts
        total_len = ctx_len + m_cnt

        if ctx_mask is None:
            ctx_m = torch.ones((bsz, ctx_len), device=device, dtype=torch.long)
        else:
            ctx_m = ctx_mask.to(device=device, dtype=torch.long)
        full_mask = torch.cat(
            [ctx_m, torch.ones((bsz, m_cnt), device=device, dtype=torch.long)], dim=1
        )
        pos_all = (full_mask.cumsum(dim=-1) - 1).clamp(min=0)
        pos_ctx = pos_all[:, :ctx_len]
        pos_z = pos_all[:, ctx_len:]

        min_val = torch.finfo(rec_dtype).min
        # Causal 4D mask for prompt prefill (S x S)
        c_ctx = torch.triu(
            torch.ones(ctx_len, ctx_len, device=device, dtype=torch.bool), diagonal=1
        )
        kp_ctx = (ctx_m == 0).unsqueeze(1).unsqueeze(2)
        eye_ctx = torch.eye(ctx_len, device=device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
        blk_ctx = (c_ctx.unsqueeze(0).unsqueeze(0) | kp_ctx) & ~eye_ctx
        attn_ctx = torch.zeros((bsz, 1, ctx_len, ctx_len), device=device, dtype=rec_dtype)
        attn_ctx = attn_ctx.masked_fill(blk_ctx, min_val)

        h_c = ctx_seq.to(dtype=rec_dtype)
        kw_ctx: dict[str, Any] = {"position_ids": pos_ctx, "attention_mask": attn_ctx}
        if backbone.rotary_emb is not None:
            kw_ctx["position_embeddings"] = backbone.rotary_emb(h_c, pos_ctx)

        kv_cache = DynamicCache()
        for layer in self.rec_layers:
            out = layer(h_c, **kw_ctx, cache=kv_cache, use_cache=True)
            h_c = out[0] if isinstance(out, tuple) else out

        # 4D mask for M thought tokens attending to [ctx_seq (masked), Z_t (bidirectional!)]
        kp_full = (full_mask == 0).unsqueeze(1).unsqueeze(2).expand(bsz, 1, m_cnt, total_len)
        attn_z = torch.zeros((bsz, 1, m_cnt, total_len), device=device, dtype=rec_dtype)
        attn_z = attn_z.masked_fill(kp_full, min_val)

        # Precompute rotary embeddings for Z_t once (only shape/dtype matters for RoPE)
        dummy_z = h_c[:, :1, :].expand(bsz, m_cnt, -1)
        kw_z: dict[str, Any] = {"position_ids": pos_z, "attention_mask": attn_z}
        if backbone.rotary_emb is not None:
            kw_z["position_embeddings"] = backbone.rotary_emb(dummy_z, pos_z)

        return {
            "prefix_kv": [
                (kv_cache.layers[li].keys, kv_cache.layers[li].values)
                for li in range(len(self.rec_layers))
            ],
            "kw_z": kw_z,
        }

    def _run_recurrent_block(
        self,
        backbone: SplitBackbone,
        ctx_seq: torch.Tensor,
        z_thoughts: torch.Tensor,
        ctx_mask: torch.Tensor | None,
        cached_prefill: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        """Run cloned layers over `z_thoughts` attending to cached prompt KV."""
        rec_dtype = next(self.rec_layers.parameters()).dtype
        if self.is_tiny:
            ctx_len = ctx_seq.shape[1]
            h = torch.cat([ctx_seq, z_thoughts], dim=1).to(dtype=rec_dtype)
            for layer in self.rec_layers:
                h = layer(h)
            return h[:, ctx_len:, :], None

        from transformers.cache_utils import DynamicCache

        prefill = (
            self._prefill_ctx_kv(backbone, ctx_seq, ctx_mask)
            if cached_prefill is None
            else cached_prefill
        )
        # Fresh DynamicCache view per step so prefix (K, V) is never mutated in-place
        step_cache = DynamicCache()
        for li, (k_pre, v_pre) in enumerate(prefill["prefix_kv"]):
            step_cache.update(k_pre, v_pre, li)

        h_z = z_thoughts.to(dtype=rec_dtype)
        kw_z = prefill["kw_z"]
        for layer in self.rec_layers:
            out = layer(h_z, **kw_z, cache=step_cache, use_cache=True)
            h_z = out[0] if isinstance(out, tuple) else out
        return h_z, prefill

    def readout_from_thoughts(self, h0: torch.Tensor, z_thoughts: torch.Tensor) -> torch.Tensor:
        """Map continuous thought registers `Z_t` -> refined Layer-22 answer state `h_t`."""
        scale = self.h_rms_scale.to(device=h0.device, dtype=torch.float32)
        u_t = z_thoughts.float() / scale  # (B, M, D)
        feat = torch.cat([u_t[:, -1, :], u_t.mean(dim=1)], dim=-1)  # (B, 2D)
        delta_u = self.readout_proj(feat)  # (B, D)
        h_ref = h0.detach().float() + delta_u * scale
        return h_ref.to(h0.dtype)

    def direct_logits_from_thoughts(
        self, backbone: SplitBackbone, z_thoughts: torch.Tensor
    ) -> torch.Tensor:
        """Direct fast readout: `rec_norm(z_t[:, -1]) -> frozen lm_head` (no Coda detour)."""
        rec_dtype = next(self.rec_layers.parameters()).dtype
        h_last = self.rec_norm(z_thoughts[:, -1, :].to(dtype=rec_dtype))
        return backbone.lm_head(h_last)

    def slot_logits_from_thoughts(
        self, backbone: SplitBackbone, z_thoughts: torch.Tensor
    ) -> torch.Tensor:
        """CODI slot readout: `rec_norm(z_t) -> frozen lm_head` over all M thought registers."""
        rec_dtype = next(self.rec_layers.parameters()).dtype
        h_slots = self.rec_norm(z_thoughts.to(dtype=rec_dtype))
        return backbone.lm_head(h_slots)

    def forward_trajectory(
        self,
        backbone: SplitBackbone,
        ctx_seq: torch.Tensor,
        h0: torch.Tensor,
        *,
        steps: int,
        ctx_mask: torch.Tensor | None = None,
        return_direct_logits: bool = False,
        return_slot_logits: bool = False,
        fp_weight: float = 0.25,
        banach_rho: float = 0.70,
    ) -> dict[str, Any]:
        """Run `T = steps` recurrent latent thinking iterations and record full trajectory.

        Returns:
          - `h_steps`: list of length `steps` of refined Layer-22 states `h_t` `(B, D)`
          - `direct_logits`: optional list of direct `rec_norm -> lm_head` logits per step
          - `slot_logits`: optional list of `(B, M, V)` logits over all thought slots per step
          - `fp_energies`: `(B, steps)` fixed-point residual energies `0.5 ||(Y_t - Z_{t-1})/s||^2`
          - `verify_energies`: `(B, steps)` learned scalar verification energies `>= 0`
          - `total_energies`: `(B, steps)` sum `fp_energies + verify_energies`
        """
        scale = self.h_rms_scale.to(device=h0.device, dtype=torch.float32)
        bsz = h0.shape[0]
        # Initialize M continuous thought registers on the Layer-22 manifold around h0.
        z_t = (
            h0.detach().float().unsqueeze(1).expand(bsz, self.num_thoughts, -1)
            + self.slot_init * scale
        )
        target_rms = h0.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-4)
        target_rms = target_rms.unsqueeze(1)  # (B, 1, 1)

        h_steps: list[torch.Tensor] = []
        d_logits: list[torch.Tensor] = []
        s_logits: list[torch.Tensor] = []
        fp_e_list: list[torch.Tensor] = []
        disp_list: list[torch.Tensor] = []
        ver_l_list: list[torch.Tensor] = []
        ver_e_list: list[torch.Tensor] = []
        cached_kw: dict[str, Any] | None = None

        for step_idx in range(steps):
            z_in = z_t
            if self.step_proj is not None:
                s_emb = self.step_proj(self._sinusoidal_step_vec(step_idx, h0.device))
                z_in = z_t + s_emb.view(1, 1, -1) * scale

            y_t, cached_kw = self._run_recurrent_block(
                backbone, ctx_seq, z_in, ctx_mask, cached_prefill=cached_kw
            )
            y_f = y_t.float()
            u_prev = z_t / scale
            u_prop = y_f / scale

            # Smooth gated residual update + RMS manifold locking (projection onto S^{D-1}).
            gate = torch.sigmoid(self.gate_proj(torch.cat([u_prev, u_prop], dim=-1)))
            z_next = z_t + gate * (y_f - z_t)
            z_rms = (z_next.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
            z_prev = z_t
            z_t = z_next * (target_rms / z_rms)

            # True executed-iteration fixed-point residual: 0.5 * mean(((G(Z_{t-1}) - Z_{t-1})/s)^2)
            # Measures exact convergence of the ACTUAL gated + RMS-projected map G!
            diff_exec = (z_t - z_prev) / scale
            fp_e = 0.5 * diff_exec.pow(2).mean(dim=(-1, -2))  # (B,)
            step_disp = (2.0 * fp_e + 1e-12).sqrt()
            disp_list.append(step_disp)

            # Scalar verification energy on updated thoughts (raw logit + softplus nats).
            u_now = z_t / scale
            v_feat = torch.cat([u_now[:, -1, :], u_now.mean(dim=1)], dim=-1)
            ver_logit = self.verify_head(v_feat).squeeze(-1)  # (B,)
            ver_e = F.softplus(ver_logit)  # (B,)

            if return_slot_logits:
                s_logits.append(self.slot_logits_from_thoughts(backbone, z_t))
            elif return_direct_logits:
                d_logits.append(self.direct_logits_from_thoughts(backbone, z_t))
            else:
                h_steps.append(self.readout_from_thoughts(h0, z_t))
            fp_e_list.append(fp_e)
            ver_l_list.append(ver_logit)
            ver_e_list.append(ver_e)

        fp_energies = torch.stack(fp_e_list, dim=1)  # (B, T)
        step_disps = torch.stack(disp_list, dim=1)  # (B, T)
        verify_logits = torch.stack(ver_l_list, dim=1)  # (B, T)
        verify_energies = torch.stack(ver_e_list, dim=1)  # (B, T)
        total_energies = fp_weight * fp_energies + verify_energies

        # Empirical trajectory contraction-ratio regularizer: penalizes realized consecutive
        # step displacements exceeding `banach_rho` (empirical stability aid, not a uniform proof).
        if steps >= 2:
            ratios = step_disps[:, 1:] / (step_disps[:, :-1].detach() + 1e-4)
            banach_loss = F.relu(ratios - banach_rho).pow(2).mean()
        else:
            banach_loss = torch.zeros((), device=h0.device, dtype=torch.float32)

        out: dict[str, Any] = {
            "fp_energies": fp_energies,
            "step_disps": step_disps,
            "banach_loss": banach_loss,
            "verify_logits": verify_logits,
            "verify_energies": verify_energies,
            "total_energies": total_energies,
        }
        if return_slot_logits:
            out["slot_logits"] = s_logits
            out["logits_final"] = s_logits[-1][:, -1, :]
        elif return_direct_logits:
            out["direct_logits"] = d_logits
            out["logits_final"] = d_logits[-1]
        else:
            out["h_steps"] = h_steps
            out["h_final"] = h_steps[-1]
        return out

    def parameter_groups(
        self, rec_lr: float, head_lr: float, weight_decay: float = 0.01
    ) -> list[dict[str, Any]]:
        rec_params = [
            p
            for p in list(self.rec_layers.parameters()) + list(self.rec_norm.parameters())
            if p.requires_grad
        ]
        head_params = [self.slot_init] + [
            p for mod in self.fp32_head_modules() for p in mod.parameters() if p.requires_grad
        ]
        return [
            {"params": rec_params, "lr": rec_lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]
