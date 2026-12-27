from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import MethodConfig


class PretrainedFactorGraphEBM(nn.Module):
    """Identity-Preserving Native-Token Pretrained Factor-Graph Compositional EBM.

    Key design (v2 — fixing v1's random-projection scrambling):
    - The latent state `Z_t` has the EXACT shape `(B, L_state, D_llm)` of the initial
      clause's Layer-22 hidden states `init_h / h_rms_scale` — ZERO random compression,
      ZERO random `state_in_proj`, 100% native Qwen3 residual stream at every hop!
    - `phi_init(init_h) = init_h / h_rms_scale` (exact identity anchor at Step 0!).
    - `psi_step(Z_{t-1}, step_h)` feeds `[Z_{t-1}*s, step_h, Z_{t-1}*s]` through 4 shared
      pretrained Qwen3 layers and applies a zero-init residual update `Z_{t-1} + delta`
      to the trailing `L_state` positions (strict identity at Step 0!).
    - `omega_read(Z_D, query_h)` feeds `[Z_D*s, query_h]` through 2 pretrained Qwen3 layers
      (at Step 0, literally identical to running Qwen3 on `init_line + query_line`!) +
      zero-init `read_proj` -> strict zero-init identity for every K >= 0!
    """

    def __init__(
        self,
        backbone: SplitBackbone,
        cfg: MethodConfig,
        *,
        step_layers: int = 4,
        read_layers: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_size = backbone.hidden_size
        self.is_tiny = backbone.is_tiny
        self.step_size = cfg.ebm_step_size
        self.epsilon = cfg.ebm_epsilon

        self.register_buffer("h_rms_scale", torch.ones(()))

        n_avail = len(backbone.coda)
        n_step = min(max(1, step_layers), n_avail)
        n_read = min(max(1, read_layers), n_avail)

        # Cloned pretrained Qwen3 Coda layers for shared 1-hop transition & readout.
        self.step_blocks = nn.ModuleList([copy.deepcopy(backbone.coda[i]) for i in range(n_step)])
        self.read_blocks = nn.ModuleList([copy.deepcopy(backbone.coda[i]) for i in range(n_read)])
        self.step_norm = copy.deepcopy(backbone.final_norm)
        self.read_norm = copy.deepcopy(backbone.final_norm)

        for p in self.parameters():
            p.requires_grad_(True)

        # Zero-init residual projection for step update: at init, psi_step(Z, x) == Z exactly!
        self.step_delta_proj = nn.Linear(self.hidden_size, self.hidden_size)
        with torch.no_grad():
            self.step_delta_proj.weight.zero_()
            self.step_delta_proj.bias.zero_()

        # Zero-init readout projection guarantees strict zero-init identity (h_ref == h0).
        self.read_proj = nn.Sequential(
            nn.RMSNorm(self.hidden_size),
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        with torch.no_grad():
            self.read_proj[-1].weight.zero_()
            self.read_proj[-1].bias.zero_()

    def move_to_device(
        self, device: torch.device, block_dtype: torch.dtype | None = None
    ) -> PretrainedFactorGraphEBM:
        self.to(device)
        if block_dtype is not None and not self.is_tiny:
            for mod in (self.step_blocks, self.read_blocks, self.step_norm, self.read_norm):
                mod.to(dtype=block_dtype)
        for mod in (self.step_delta_proj, self.read_proj):
            mod.to(dtype=torch.float32)
        self.h_rms_scale = self.h_rms_scale.to(device=device, dtype=torch.float32)
        return self

    @torch.no_grad()
    def set_latent_scale(self, h_ref: torch.Tensor) -> float:
        rms = h_ref.detach().float().pow(2).mean().sqrt().clamp(min=1e-4)
        self.h_rms_scale.fill_(float(rms.item()))
        return float(self.h_rms_scale.item())

    def _run_pretrained_blocks(
        self,
        backbone: SplitBackbone,
        blocks: nn.ModuleList,
        norm: nn.Module,
        x: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        block_dtype = next(blocks.parameters()).dtype
        h = x.to(dtype=block_dtype)
        if self.is_tiny:
            for layer in blocks:
                h = layer(h)
        else:
            kwargs = backbone._hf_layer_kwargs(h, attention_mask=mask)
            for layer in blocks:
                out = layer(h, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
        return norm(h).float()

    def phi_init(self, init_h: torch.Tensor) -> torch.Tensor:
        """Exact identity anchor: native Layer-22 tokens of `init_h` in unit-RMS coordinates."""
        scale = self.h_rms_scale.to(device=init_h.device, dtype=torch.float32)
        return init_h.detach().float() / scale

    def psi_step(
        self,
        backbone: SplitBackbone,
        z_prev: torch.Tensor,
        z_mask: torch.Tensor,
        step_h: torch.Tensor,
        step_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Shared 1-hop transition: `[Z_{t-1}*s, step_h, Z_{t-1}*s]` -> `Z_{t-1} + delta`."""
        l_state = z_prev.shape[1]
        scale = self.h_rms_scale.to(device=z_prev.device, dtype=torch.float32)
        z_scaled = z_prev.float() * scale
        seq = torch.cat([z_scaled, step_h.float(), z_scaled], dim=1)
        mask = torch.cat([z_mask.long(), step_mask.long(), z_mask.long()], dim=1)
        out = self._run_pretrained_blocks(backbone, self.step_blocks, self.step_norm, seq, mask)
        raw_delta = self.step_delta_proj(out[:, -l_state:, :])
        delta = 2.0 * torch.tanh(raw_delta / 2.0)
        return z_prev.float() + delta * z_mask.float().unsqueeze(-1)

    def omega_read(
        self,
        backbone: SplitBackbone,
        z_last: torch.Tensor,
        z_mask: torch.Tensor,
        query_h: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Readout factor: `[Z_D*s, query_h]` -> bounded bottleneck shift `delta_u: (B, D)`."""
        scale = self.h_rms_scale.to(device=z_last.device, dtype=torch.float32)
        seq = torch.cat([z_last.float() * scale, query_h.float()], dim=1)
        mask = torch.cat([z_mask.long(), query_mask.long()], dim=1)
        out = self._run_pretrained_blocks(backbone, self.read_blocks, self.read_norm, seq, mask)
        raw = self.read_proj(out[:, -1, :])
        return 3.0 * torch.tanh(raw / 3.0)

    def forward_equilibrium(
        self,
        backbone: SplitBackbone,
        init_h: torch.Tensor,
        init_mask: torch.Tensor,
        step_hs: torch.Tensor | None,
        step_masks: torch.Tensor | None,
        query_h: torch.Tensor,
        query_mask: torch.Tensor,
        h0: torch.Tensor,
        *,
        state_noise_std: float = 0.03,
        u0_override: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute equilibrium minimum `h_ans*` of `E(x, Z, u_ans)` (1st-order train)."""
        scale = self.h_rms_scale.to(device=h0.device, dtype=torch.float32)
        u0 = (h0.detach().float() / scale) if u0_override is None else u0_override.detach().float()

        z = self.phi_init(init_h)
        if step_hs is not None and step_masks is not None and step_hs.shape[1] > 0:
            n_hops = int(step_hs.shape[1])
            for t in range(n_hops):
                z_in = (
                    z + torch.randn_like(z) * state_noise_std
                    if (self.training and state_noise_std > 0)
                    else z
                )
                z = self.psi_step(backbone, z_in, init_mask, step_hs[:, t], step_masks[:, t])

        z_read = (
            z + torch.randn_like(z) * state_noise_std
            if (self.training and state_noise_std > 0)
            else z
        )
        delta_u = self.omega_read(backbone, z_read, init_mask, query_h, query_mask)
        u_star = u0 + delta_u
        return (u_star * scale).to(h0.dtype)

    def joint_energy(
        self,
        backbone: SplitBackbone,
        z0_target: torch.Tensor,
        init_mask: torch.Tensor,
        step_hs: torch.Tensor | None,
        step_masks: torch.Tensor | None,
        query_h: torch.Tensor,
        query_mask: torch.Tensor,
        z_seq: torch.Tensor,
        u_ans: torch.Tensor,
        u0: torch.Tensor,
    ) -> torch.Tensor:
        """Joint compositional scalar energy `E(x, Z, u_ans)` of shape `(B,)`."""
        e_total = 0.5 * (z_seq[:, 0] - z0_target).pow(2).mean(dim=(-1, -2))

        if step_hs is not None and step_masks is not None and step_hs.shape[1] > 0:
            bsz, n_hops, seg_len, dim = step_hs.shape
            l_state = z_seq.shape[2]
            z_prev = z_seq[:, :-1].reshape(bsz * n_hops, l_state, dim)
            z_curr = z_seq[:, 1:].reshape(bsz * n_hops, l_state, dim)
            zm_flat = init_mask.unsqueeze(1).expand(bsz, n_hops, l_state).reshape(
                bsz * n_hops, l_state
            )
            sh_flat = step_hs.reshape(bsz * n_hops, seg_len, dim)
            sm_flat = step_masks.reshape(bsz * n_hops, seg_len)
            z_pred = self.psi_step(backbone, z_prev, zm_flat, sh_flat, sm_flat)
            e_steps = 0.5 * (z_curr - z_pred).pow(2).mean(dim=(-1, -2)).view(bsz, n_hops)
            e_total = e_total + e_steps.sum(dim=1)

        delta_u = self.omega_read(backbone, z_seq[:, -1], init_mask, query_h, query_mask)
        u_target = u0 + delta_u
        e_read = 0.5 * (u_ans - u_target).pow(2).mean(dim=-1)
        return e_total + 0.1 * e_read

    def refine(
        self,
        backbone: SplitBackbone,
        init_h: torch.Tensor,
        init_mask: torch.Tensor,
        step_hs: torch.Tensor | None,
        step_masks: torch.Tensor | None,
        query_h: torch.Tensor,
        query_mask: torch.Tensor,
        h0: torch.Tensor,
        *,
        steps: int,
        step_size_z: float = 0.4,
        step_size_u: float = 0.4,
        epsilon: float | None = None,
        relative_eps: bool = True,
        grad_clip: float = 5.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run K steps of simultaneous gradient descent on joint scalar energy E(x, Z, u)."""
        if steps <= 0:
            return h0, {
                "ebm_steps": 0.0,
                "ebm_energy_start": 0.0,
                "ebm_energy_end": 0.0,
                "ebm_energy_drop": 0.0,
            }

        eps = self.epsilon if epsilon is None else epsilon
        scale = self.h_rms_scale.to(device=h0.device, dtype=torch.float32)
        u0 = h0.detach().float() / scale
        bsz = h0.shape[0]
        l_state = init_h.shape[1]
        n_hops = 0 if (step_hs is None) else int(step_hs.shape[1])

        z0_target = self.phi_init(init_h)
        # Initialize all Z_t at the native initial-state anchor Z_0 (strict identity at init!).
        z_seq = z0_target.unsqueeze(1).expand(bsz, n_hops + 1, l_state, self.hidden_size).clone()
        u_ans = u0.clone()

        if relative_eps:
            max_u_norm = eps * u0.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            max_u_norm = torch.full(
                (bsz, 1), float(eps) / float(scale.item()), device=h0.device, dtype=torch.float32
            )

        z_scale = float(l_state * self.hidden_size)
        u_scale = float(self.hidden_size) * 10.0

        with torch.enable_grad():
            e_start = float(
                self.joint_energy(
                    backbone,
                    z0_target,
                    init_mask,
                    step_hs,
                    step_masks,
                    query_h,
                    query_mask,
                    z_seq,
                    u_ans,
                    u0,
                )
                .mean()
                .detach()
            )
            for _ in range(steps):
                z_var = z_seq.detach().requires_grad_(True)
                u_var = u_ans.detach().requires_grad_(True)
                e = self.joint_energy(
                    backbone,
                    z0_target,
                    init_mask,
                    step_hs,
                    step_masks,
                    query_h,
                    query_mask,
                    z_var,
                    u_var,
                    u0,
                )
                grad_z, grad_u = torch.autograd.grad(e.sum(), (z_var, u_var), create_graph=False)
                gz = z_scale * grad_z.detach()
                gu = u_scale * grad_u.detach()
                if grad_clip > 0.0:
                    gz_rms = (gz.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                    gz = gz * torch.clamp(grad_clip / gz_rms, max=1.0)
                    gu_rms = (gu.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                    gu = gu * torch.clamp(grad_clip / gu_rms, max=1.0)
                z_seq = z_var.detach() - step_size_z * gz
                u_next = u_var.detach() - step_size_u * gu
                delta_u = u_next - u0
                delta_norm = (delta_u.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
                u_ans = u0 + delta_u * torch.clamp(max_u_norm / delta_norm, max=1.0)
            e_end = float(
                self.joint_energy(
                    backbone,
                    z0_target,
                    init_mask,
                    step_hs,
                    step_masks,
                    query_h,
                    query_mask,
                    z_seq,
                    u_ans,
                    u0,
                )
                .mean()
                .detach()
            )

        h_refined = (u_ans * scale).to(h0.dtype)
        return h_refined, {
            "ebm_steps": float(steps),
            "ebm_energy_start": e_start,
            "ebm_energy_end": e_end,
            "ebm_energy_drop": e_start - e_end,
        }

    def parameter_groups(
        self, block_lr: float, head_lr: float, weight_decay: float = 0.01
    ) -> list[dict[str, Any]]:
        block_params = (
            list(self.step_blocks.parameters())
            + list(self.read_blocks.parameters())
            + list(self.step_norm.parameters())
            + list(self.read_norm.parameters())
        )
        head_params = list(self.step_delta_proj.parameters()) + list(self.read_proj.parameters())
        return [
            {"params": block_params, "lr": block_lr, "weight_decay": weight_decay},
            {"params": head_params, "lr": head_lr, "weight_decay": weight_decay},
        ]
