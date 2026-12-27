from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.methods.ebm_pretrained import _inject_lora


class ToricPhaseEBM(nn.Module):
    """Toric Phase-Space (S^1)^K / SO(2)-Equivariant Recurrent EBM for Deep Modular Chains.

    Solves the topological obstruction of Euclidean balls (pi_1(B) = 0) on cyclic/modular
    state tracking (`d2`, `d3`, `d4`, group word problems):
      - Represents `M` continuous latent registers on a product torus `(S^1)^K` via unit-norm
        complex pairs `z_{m,k} = (cos theta, sin theta) in S^1 subset R^2`.
      - Each recurrent step executes a learned **register-routing + SO(2) rotation** directly
        conditioned on the frozen LLM's prompt `ctx_seq`:
            1. Attention reads instruction `t` from `ctx_seq` (no hardcoded line parser!).
            2. Row-stochastic routing `A_t in R^{M x M}` selects the source register per slot.
            3. Exact SO(2) isometry rotates each circle `S^1` by learned angle `dtheta_{t,m,k}`:
                   [x', y'] = [x cos(phi) - y sin(phi), x sin(phi) + y cos(phi)]
            4. Soft write-gate `g_t in [0, 1]` updates ONLY the modified slot while preserving
               all untouched registers on `(S^1)^K` (exact isometry -> zero norm drift!).
      - Defines the natural **Kuramoto / XY Topological Phase Energy**:
            E_torus(Z_t, Z_{t-1}) = mean_{m,k} (1 - <z_{t,m,k}, z_{t-1,m,k}>) in [0, 2]
        which drops to 0.000 at exact phase-locked equilibrium on the torus.
    """

    def __init__(
        self,
        backbone: SplitBackbone,
        *,
        num_ctx_layers: int = 2,
        num_registers: int = 6,
        num_circles: int = 64,
        d_ctrl: int = 256,
        use_lora: bool = False,
        lora_rank: int = 16,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_size = backbone.hidden_size
        self.is_tiny = backbone.is_tiny
        self.num_registers = num_registers
        self.num_circles = num_circles
        self.d_ctrl = d_ctrl
        self.phase_dim = num_circles * 2

        # Lightweight pretrained context encoder over frozen Layer-22 prompt `ctx_seq`
        n_avail = len(backbone.coda)
        n_use = min(max(1, num_ctx_layers), n_avail)
        self.ctx_layers = nn.ModuleList(
            [copy.deepcopy(backbone.coda[i]) for i in range(n_use)]
        )
        self.ctx_norm = copy.deepcopy(backbone.final_norm)
        if use_lora and not backbone.is_tiny:
            _inject_lora(self.ctx_layers, rank=lora_rank, alpha=2.0 * lora_rank)
            for p in self.ctx_norm.parameters():
                p.requires_grad_(True)
        else:
            for p in list(self.ctx_layers.parameters()) + list(self.ctx_norm.parameters()):
                p.requires_grad_(True)

        self.register_buffer("h_rms_scale", torch.ones(()))

        # Project prompt token sequence into compact controller key/value space (fp32)
        self.ctx_proj = nn.Sequential(
            nn.RMSNorm(self.hidden_size),
            nn.Linear(self.hidden_size, d_ctrl),
        )

        # Initializer: reads prompt summary + init tokens -> initial phases Z_0 on (S^1)^{M x K}
        self.init_queries = nn.Parameter(torch.randn(1, num_registers, d_ctrl) * 0.05)
        self.init_attn = nn.MultiheadAttention(
            d_ctrl, num_heads=4, dropout=dropout, batch_first=True
        )
        self.init_to_phase = nn.Sequential(
            nn.RMSNorm(d_ctrl),
            nn.Linear(d_ctrl, d_ctrl),
            nn.SiLU(),
            nn.Linear(d_ctrl, self.phase_dim),
        )

        # Step-t Instruction Reader: queries `ctx_seq` via learned step query + phase state
        self.max_steps = 16
        self.step_queries = nn.Parameter(torch.randn(self.max_steps, d_ctrl) * 0.05)
        self.phase_to_ctrl = nn.Sequential(
            nn.Linear(self.phase_dim, d_ctrl),
            nn.SiLU(),
        )
        self.step_attn = nn.MultiheadAttention(
            d_ctrl, num_heads=4, dropout=dropout, batch_first=True
        )

        # Produces:
        #   - routing logits A_t: (M, M) which source register feeds each destination register
        #   - rotation angles dtheta_t: (M, K) exact SO(2) angle per circle S^1
        #   - write gate g_t: (M, 1) which destination register gets updated at step t
        self.ctrl_norm = nn.RMSNorm(d_ctrl * 2)
        self.route_head = nn.Linear(d_ctrl * 2, num_registers * num_registers)
        self.angle_head = nn.Sequential(
            nn.Linear(d_ctrl * 2, d_ctrl),
            nn.SiLU(),
            nn.Linear(d_ctrl, num_registers * num_circles),
        )
        self.gate_head = nn.Linear(d_ctrl * 2, num_registers)
        nn.init.zeros_(self.angle_head[-1].weight)
        nn.init.zeros_(self.angle_head[-1].bias)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.constant_(self.gate_head.bias, -1.0)

        # Query-conditioned Readout: uses prompt's final question token to select target register
        # and maps its toric phase state `(cos, sin)^K` into the frozen LLM's `lm_head` space!
        self.readout_query = nn.Linear(d_ctrl, d_ctrl)
        self.reg_keys = nn.Parameter(torch.randn(num_registers, d_ctrl) * 0.1)
        self.phase_to_hidden = nn.Sequential(
            nn.Linear(self.phase_dim + d_ctrl, self.hidden_size),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, self.hidden_size),
        )

    def fp32_modules(self) -> list[nn.Module]:
        return [
            self.ctx_proj,
            self.init_attn,
            self.init_to_phase,
            self.phase_to_ctrl,
            self.step_attn,
            self.ctrl_norm,
            self.route_head,
            self.angle_head,
            self.gate_head,
            self.readout_query,
            self.phase_to_hidden,
        ]

    def move_to_device(
        self, device: torch.device, ctx_dtype: torch.dtype | None = None
    ) -> ToricPhaseEBM:
        self.to(device)
        if ctx_dtype is not None and not self.is_tiny:
            self.ctx_layers.to(dtype=ctx_dtype)
            self.ctx_norm.to(dtype=ctx_dtype)
        for mod in self.fp32_modules():
            mod.to(dtype=torch.float32)
        self.init_queries.data = self.init_queries.data.to(device=device, dtype=torch.float32)
        self.step_queries.data = self.step_queries.data.to(device=device, dtype=torch.float32)
        self.reg_keys.data = self.reg_keys.data.to(device=device, dtype=torch.float32)
        self.h_rms_scale = self.h_rms_scale.to(device=device, dtype=torch.float32)
        return self

    @staticmethod
    def _normalize_torus(z: torch.Tensor) -> torch.Tensor:
        """Project `(..., K, 2)` onto exact unit circles `(S^1)^K`."""
        norm = (z.pow(2).sum(dim=-1, keepdim=True) + 1e-8).sqrt()
        return z / norm

    @staticmethod
    def _so2_rotate(z: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """Exact SO(2) isometry on every circle S^1: `z: (..., K, 2)`, `phi: (..., K)`."""
        c = torch.cos(phi)
        s = torch.sin(phi)
        x, y = z[..., 0], z[..., 1]
        return torch.stack([x * c - y * s, x * s + y * c], dim=-1)

    def encode_prompt(
        self,
        backbone: SplitBackbone,
        ctx_seq: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        ctx_dtype = next(self.ctx_layers.parameters()).dtype
        h = ctx_seq.to(dtype=ctx_dtype)
        if self.is_tiny:
            for layer in self.ctx_layers:
                h = layer(h)
        else:
            kwargs = backbone._hf_layer_kwargs(h, attention_mask=ctx_mask)
            for layer in self.ctx_layers:
                out = layer(h, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
        h_n = self.ctx_norm(h).float()
        mem = self.ctx_proj(h_n)  # (B, S, d_ctrl)
        kpm = None if ctx_mask is None else (ctx_mask == 0)
        return mem, kpm

    def readout_logits(
        self, backbone: SplitBackbone, z_torus: torch.Tensor, q_vec: torch.Tensor
    ) -> torch.Tensor:
        """Select target register via prompt question vector and decode via frozen `lm_head`."""
        bsz = z_torus.shape[0]
        q_proj = self.readout_query(q_vec)  # (B, d_ctrl)
        reg_scores = torch.matmul(q_proj, self.reg_keys.t()) / (self.d_ctrl**0.5)  # (B, M)
        reg_w = F.softmax(reg_scores, dim=-1)  # (B, M)

        z_flat = z_torus.reshape(bsz, self.num_registers, self.phase_dim)
        z_sel = torch.einsum("bm,bmd->bd", reg_w, z_flat)  # (B, 2K)
        h_out = self.phase_to_hidden(torch.cat([z_sel, q_vec], dim=-1))  # (B, D)
        lm_w = backbone.lm_head.weight.detach()
        h_normed = backbone.final_norm(h_out.to(dtype=lm_w.dtype))
        return F.linear(h_normed, lm_w).float()

    def forward_trajectory(
        self,
        backbone: SplitBackbone,
        ctx_seq: torch.Tensor,
        *,
        steps: int,
        ctx_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run `T = steps` SO(2)-equivariant toric phase transitions + Kuramoto energy tracking."""
        mem, kpm = self.encode_prompt(backbone, ctx_seq, ctx_mask=ctx_mask)
        bsz = mem.shape[0]
        q_final = mem[:, -1, :]  # (B, d_ctrl) question summary

        # Initialize M phase registers Z_0 on (S^1)^K from prompt initial state
        init_q = self.init_queries.expand(bsz, -1, -1)
        init_ctx, _ = self.init_attn(init_q, mem, mem, key_padding_mask=kpm, need_weights=False)
        z_raw = self.init_to_phase(init_ctx).reshape(bsz, self.num_registers, self.num_circles, 2)
        z_t = self._normalize_torus(z_raw)  # (B, M, K, 2)

        logits_steps: list[torch.Tensor] = []
        torus_e_list: list[torch.Tensor] = []

        for step_idx in range(steps):
            sq = self.step_queries[min(step_idx, self.max_steps - 1)].view(1, 1, -1)
            z_summary = self.phase_to_ctrl(
                z_t.reshape(bsz, self.num_registers, self.phase_dim)
            ).mean(dim=1, keepdim=True)  # (B, 1, d_ctrl)
            step_q = sq.expand(bsz, 1, -1) + z_summary
            inst_vec, _ = self.step_attn(
                step_q, mem, mem, key_padding_mask=kpm, need_weights=False
            )
            ctrl = self.ctrl_norm(
                torch.cat([inst_vec.squeeze(1), z_summary.squeeze(1)], dim=-1)
            )  # (B, 2*d_ctrl)

            # 1. Soft register routing A_t: (B, M_dst, M_src)
            route_logits = self.route_head(ctrl).reshape(
                bsz, self.num_registers, self.num_registers
            )
            route_w = F.softmax(route_logits, dim=-1)
            z_src = torch.einsum("bij,bjkc->bikc", route_w, z_t)
            z_src = self._normalize_torus(z_src)

            # 2. Exact SO(2) phase rotation on every circle S^1
            dtheta = self.angle_head(ctrl).reshape(bsz, self.num_registers, self.num_circles)
            z_rot = self._so2_rotate(z_src, dtheta)

            # 3. Gated write onto the torus (untouched registers stay 100% invariant!)
            gate = torch.sigmoid(self.gate_head(ctrl)).view(bsz, self.num_registers, 1, 1)
            z_next = self._normalize_torus((1.0 - gate) * z_t + gate * z_rot)

            # 4. Kuramoto / XY Topological Phase Energy: mean(1 - cos(theta_t - theta_{t-1}))
            cos_sim = (z_next * z_t).sum(dim=-1)  # (B, M, K)
            e_torus = (1.0 - cos_sim).mean(dim=(-1, -2))  # (B,) in [0, 2]

            z_t = z_next
            torus_e_list.append(e_torus)
            logits_steps.append(self.readout_logits(backbone, z_t, q_final))

        torus_energies = torch.stack(torus_e_list, dim=1)  # (B, T)
        return {
            "logits_steps": logits_steps,
            "logits_final": logits_steps[-1],
            "torus_energies": torus_energies,
            "z_final": z_t,
        }

    def parameter_groups(
        self, ctx_lr: float, head_lr: float, weight_decay: float = 0.01
    ) -> list[dict[str, Any]]:
        ctx_params = [
            p
            for p in list(self.ctx_layers.parameters()) + list(self.ctx_norm.parameters())
            if p.requires_grad
        ]
        head_params = [self.init_queries, self.step_queries, self.reg_keys] + [
            p for mod in self.fp32_modules() for p in mod.parameters() if p.requires_grad
        ]
        return [
            {"params": ctx_params, "lr": ctx_lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]
