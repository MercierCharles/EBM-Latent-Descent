from __future__ import annotations

import math

import torch
import torch.nn as nn

from latent_posttrain.config import MethodConfig


def _apply_rope_1d(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Apply 1D RoPE to `x: (B, H, T, Dh)` using local segment positions `pos: (B, T)`."""
    dh = x.shape[-1]
    half = dh // 2
    freqs = torch.exp(
        torch.arange(half, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / half)
    )
    ang = pos.float().unsqueeze(1).unsqueeze(-1) * freqs.view(1, 1, 1, -1)
    cos_a, sin_a = ang.cos().to(x.dtype), ang.sin().to(x.dtype)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos_a - x2 * sin_a, x1 * sin_a + x2 * cos_a], dim=-1)


class _RoPESegmentBlock(nn.Module):
    """Lightweight RoPE self-attention block for shift-invariant line/clause encoding."""

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.norm1 = nn.RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.RMSNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor, pos: torch.Tensor
    ) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(self.norm1(x)).view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = [t.transpose(1, 2) for t in qkv.unbind(dim=2)]
        q = _apply_rope_1d(q, pos)
        k = _apply_rope_1d(k, pos)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~mask.bool()[:, None, None, :], -1e9)
        attn = self.drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        x = x + self.drop(self.out_proj(out))
        return x + self.mlp(self.norm2(x))


class _LineEncoder(nn.Module):
    """Encode a token-embedding segment `(B, L, D_in)` into a fixed `(B, d_seg)` vector."""

    def __init__(
        self, in_dim: int, d_seg: int = 256, num_layers: int = 2, dropout: float = 0.0
    ) -> None:
        super().__init__()
        n_heads = 4
        while n_heads > 1 and d_seg % n_heads != 0:
            n_heads -= 1
        self.in_norm = nn.RMSNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, d_seg)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_seg) * 0.02)
        self.blocks = nn.ModuleList(
            [_RoPESegmentBlock(d_seg, n_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_norm = nn.RMSNorm(d_seg)

    def forward(self, seg_embeds: torch.Tensor, seg_mask: torch.Tensor) -> torch.Tensor:
        bsz, seg_len, _ = seg_embeds.shape
        x = self.in_proj(self.in_norm(seg_embeds.float()))
        cls = self.cls_token.expand(bsz, 1, -1)
        x = torch.cat([cls, x], dim=1)  # (B, 1 + L, d_seg)
        cls_mask = torch.ones((bsz, 1), device=seg_mask.device, dtype=torch.bool)
        full_mask = torch.cat([cls_mask, seg_mask.bool()], dim=1)
        pos = torch.arange(seg_len + 1, device=seg_embeds.device).unsqueeze(0).expand(bsz, -1)
        for blk in self.blocks:
            x = blk(x, full_mask, pos)
        return self.out_norm(x[:, 0, :])


class _TransitionMLP(nn.Module):
    """Residual gated state-transition MLP: (z_prev, c_t) -> z_next in canonical state space."""

    def __init__(self, d_z: int, d_seg: int, hidden_mult: int = 3, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm_z = nn.RMSNorm(d_z)
        self.norm_c = nn.RMSNorm(d_seg)
        self.c_gate = nn.Linear(d_seg, d_z)
        inner = d_z * hidden_mult
        self.net = nn.Sequential(
            nn.Linear(d_z * 2 + d_seg, inner),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(inner, inner),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(inner, d_z),
        )
        self.out_norm = nn.RMSNorm(d_z)

    def forward(self, z_prev: torch.Tensor, c_t: torch.Tensor) -> torch.Tensor:
        zn = self.norm_z(z_prev)
        cn = self.norm_c(c_t)
        inter = zn * self.c_gate(cn)
        delta = self.net(torch.cat([zn, cn, inter], dim=-1))
        return self.out_norm(z_prev + delta)


class FactorGraphEnergyModule(nn.Module):
    """Compositional Factor-Graph Energy-Based Latent Descent on a frozen LLM backbone.

    Decomposes a D-step reasoning prompt into local shift-invariant clause embeddings
    `c_0` (initial state), `c_1 .. c_D` (update clauses), and `c_q` (query), and defines
    a joint compositional scalar energy over the latent trajectory `Z = (z_0, ..., z_D)`
    and the Coda bottleneck vector `u_ans = h_ans / rms_scale`:

        E(c, Z, u_ans) = E_init(c_0, z_0)
                       + sum_{t=1}^{D} E_step(c_t, z_{t-1}, z_t)
                       + E_readout(c_q, z_D, u_ans)

    All hops share the exact same local factor `E_step`, breaking the exponential multi-hop
    parity barrier down to O(1) local transitions and enabling genuine K-step wave
    propagation and zero-shot OOD depth extrapolation (train on D=0,1,2 -> test on D=4,6,8).
    """

    def __init__(
        self,
        hidden_size: int,
        cfg: MethodConfig,
        *,
        d_z: int = 256,
        d_seg: int = 256,
        seg_layers: int = 2,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.d_z = d_z
        self.d_seg = d_seg
        self.step_size = cfg.ebm_step_size
        self.epsilon = cfg.ebm_epsilon
        drop = cfg.ebm_dropout

        self.register_buffer("h_rms_scale", torch.ones(()))

        # Shift-invariant clause encoders operating on frozen LLM token embeddings.
        self.init_encoder = _LineEncoder(
            hidden_size, d_seg=d_seg, num_layers=seg_layers, dropout=drop
        )
        self.step_encoder = _LineEncoder(
            hidden_size, d_seg=d_seg, num_layers=seg_layers, dropout=drop
        )
        self.query_encoder = _LineEncoder(
            hidden_size, d_seg=d_seg, num_layers=seg_layers, dropout=drop
        )

        # Factor 1: E_init(c_0, z_0) = (1 / 2 d_z) ||z_0 - phi_init(c_0)||^2
        self.phi_init = nn.Sequential(
            nn.Linear(d_seg, d_z * 2),
            nn.SiLU(),
            nn.Linear(d_z * 2, d_z),
            nn.RMSNorm(d_z),
        )

        # Factor 2 (SHARED across all hops t = 1..D): E_step(c_t, z_{t-1}, z_t)
        self.psi_step = _TransitionMLP(d_z=d_z, d_seg=d_seg, hidden_mult=3, dropout=drop)

        # Factor 3: E_readout(c_q, z_D, u_ans) = (1 / 2 D) ||u_ans - (u_0 + omega(z_D, c_q))||^2
        # Zero-init final projection guarantees strict zero-init identity (u_ans == u_0).
        self.q_gate = nn.Linear(d_seg, d_z)
        self.omega_read = nn.Sequential(
            nn.Linear(d_z * 2 + d_seg, hidden_size),
            nn.SiLU(),
            nn.Dropout(drop),
            nn.Linear(hidden_size, hidden_size),
        )
        with torch.no_grad():
            self.omega_read[-1].weight.zero_()
            self.omega_read[-1].bias.zero_()

    @torch.no_grad()
    def set_latent_scale(self, h_ref: torch.Tensor) -> float:
        rms = h_ref.detach().float().pow(2).mean().sqrt().clamp(min=1e-4)
        self.h_rms_scale.fill_(float(rms.item()))
        return float(self.h_rms_scale.item())

    def encode_clauses(
        self,
        init_emb: torch.Tensor,
        init_mask: torch.Tensor,
        step_embs: torch.Tensor | None,
        step_masks: torch.Tensor | None,
        query_emb: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor | None]:
        """Encode all prompt clauses ONCE before K-step factor-graph energy descent.

        `step_embs`: `(B, D, L_step, hidden_size)` or `None` when `D == 0`.
        """
        c_init = self.init_encoder(init_emb, init_mask)  # (B, d_seg)
        c_query = self.query_encoder(query_emb, query_mask)  # (B, d_seg)
        c_steps: torch.Tensor | None = None
        if step_embs is not None and step_masks is not None and step_embs.shape[1] > 0:
            bsz, n_steps, seg_len, dim = step_embs.shape
            flat_e = step_embs.reshape(bsz * n_steps, seg_len, dim)
            flat_m = step_masks.reshape(bsz * n_steps, seg_len)
            c_steps = self.step_encoder(flat_e, flat_m).view(bsz, n_steps, self.d_seg)
        return {"c_init": c_init, "c_steps": c_steps, "c_query": c_query}

    def joint_energy(
        self,
        clauses: dict[str, torch.Tensor | None],
        z_seq: torch.Tensor,
        u_ans: torch.Tensor,
        u0: torch.Tensor,
    ) -> torch.Tensor:
        """Compute total compositional scalar energy `E(c, Z, u_ans)` of shape `(B,)`.

        `z_seq`: `(B, D + 1, d_z)` where `z_seq[:, 0]` is initial state and `z_seq[:, t]`
        is the latent state after hop `t`.
        """
        c_init = clauses["c_init"]
        c_steps = clauses["c_steps"]
        c_query = clauses["c_query"]
        assert c_init is not None and c_query is not None

        # 1. Initial-state factor: E_init(c_0, z_0)
        z0_target = self.phi_init(c_init)
        e_total = 0.5 * (z_seq[:, 0, :] - z0_target).pow(2).mean(dim=-1)

        # 2. Shared 1-hop transition factors: sum_{t=1}^D E_step(c_t, z_{t-1}, z_t)
        if c_steps is not None and c_steps.shape[1] > 0:
            bsz, n_steps, _ = c_steps.shape
            z_prev = z_seq[:, :-1, :].reshape(bsz * n_steps, self.d_z)
            z_curr = z_seq[:, 1:, :].reshape(bsz * n_steps, self.d_z)
            c_flat = c_steps.reshape(bsz * n_steps, self.d_seg)
            z_pred = self.psi_step(z_prev, c_flat)
            e_steps = 0.5 * (z_curr - z_pred).pow(2).mean(dim=-1).view(bsz, n_steps)
            e_total = e_total + e_steps.sum(dim=1)

        # 3. Readout factor connecting final latent state z_D + query -> Coda bottleneck u_ans.
        # Bound delta_u smoothly so e_read stays O(1) and never explodes z_D gradients.
        z_last = z_seq[:, -1, :]
        q_inter = z_last * self.q_gate(c_query)
        raw_delta = self.omega_read(torch.cat([z_last, c_query, q_inter], dim=-1))
        delta_u = 3.0 * torch.tanh(raw_delta / 3.0)
        u_target = u0 + delta_u
        e_read = 0.5 * (u_ans - u_target).pow(2).mean(dim=-1)
        return e_total + 0.1 * e_read

    def refine(
        self,
        clauses: dict[str, torch.Tensor | None],
        h0: torch.Tensor,
        *,
        steps: int,
        step_size_z: float = 0.4,
        step_size_u: float = 0.35,
        epsilon: float | None = None,
        relative_eps: bool = True,
        create_graph: bool = False,
        grad_clip: float = 5.0,
        u0_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Run K steps of simultaneous gradient descent on the joint factor-graph energy.

        At each step k = 1..K, computes exact gradients `(grad_Z, grad_u)` of the scalar
        energy `E(c, Z, u_ans)` and updates all latent states simultaneously. Information
        propagates hop-by-hop across `Z` as K increases.
        """
        if steps <= 0:
            return h0, {
                "ebm_steps": 0.0,
                "ebm_energy_start": 0.0,
                "ebm_energy_end": 0.0,
                "ebm_energy_drop": 0.0,
            }

        eps = self.epsilon if epsilon is None else epsilon
        scale = self.h_rms_scale.to(device=h0.device, dtype=torch.float32)
        u0 = (
            (h0.detach().float() / scale)
            if u0_override is None
            else u0_override.detach().float()
        )
        bsz = h0.shape[0]
        c_steps = clauses["c_steps"]
        n_hops = 0 if c_steps is None else int(c_steps.shape[1])

        z_seq = torch.zeros((bsz, n_hops + 1, self.d_z), device=h0.device, dtype=torch.float32)
        u_ans = u0.clone()

        if relative_eps:
            max_u_norm = eps * u0.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        else:
            max_u_norm = torch.full(
                (bsz, 1), float(eps) / float(scale.item()), device=h0.device, dtype=torch.float32
            )

        cl_eff: dict[str, torch.Tensor | None] = (
            clauses
            if create_graph
            else {
                k: (v.detach() if isinstance(v, torch.Tensor) else None)
                for k, v in clauses.items()
            }
        )

        with torch.enable_grad():
            e_start = float(self.joint_energy(cl_eff, z_seq, u_ans, u0).mean().detach())
            for _ in range(steps):
                z_var = z_seq if create_graph else z_seq.detach()
                u_var = u_ans if create_graph else u_ans.detach()
                if not z_var.requires_grad:
                    z_var = z_var.requires_grad_(True)
                if not u_var.requires_grad:
                    u_var = u_var.requires_grad_(True)

                e = self.joint_energy(cl_eff, z_var, u_var, u0)
                grad_z, grad_u = torch.autograd.grad(
                    e.sum(), (z_var, u_var), create_graph=create_graph
                )
                gz = float(self.d_z) * grad_z
                # Rescale readout gradient by 10x to match the 0.1 readout energy weight.
                gu = float(self.hidden_size) * 10.0 * grad_u
                if grad_clip > 0.0:
                    gz_rms = (gz.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                    gz = gz * torch.clamp(grad_clip / gz_rms, max=1.0)
                    gu_rms = (gu.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
                    gu = gu * torch.clamp(grad_clip / gu_rms, max=1.0)

                z_seq = z_var - step_size_z * gz
                u_next = u_var - step_size_u * gu
                delta_u = u_next - u0
                delta_norm = (delta_u.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
                u_ans = u0 + delta_u * torch.clamp(max_u_norm / delta_norm, max=1.0)
            e_end = float(self.joint_energy(cl_eff, z_seq, u_ans, u0).mean().detach())

        h_refined = (u_ans * scale).to(h0.dtype)
        return h_refined, {
            "ebm_steps": float(steps),
            "ebm_energy_start": e_start,
            "ebm_energy_end": e_end,
            "ebm_energy_drop": e_start - e_end,
        }
