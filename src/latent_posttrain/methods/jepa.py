from __future__ import annotations

import copy
from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.base import LatentModule, LatentOutput


def vicreg_regularization(
    z: torch.Tensor, *, gamma: float = 1.0, eps: float = 1e-4
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Variance + covariance anti-collapse terms for JEPA latent representations."""
    flat = z.reshape(-1, z.shape[-1]).float()
    if flat.shape[0] < 2:
        zero = z.new_zeros(())
        return zero, zero, 0.0

    centered = flat - flat.mean(dim=0, keepdim=True)
    std = torch.sqrt(centered.var(dim=0, unbiased=False) + eps)
    var_loss = F.relu(gamma - std).mean()

    cov = (centered.T @ centered) / max(flat.shape[0] - 1, 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = off_diag.pow(2).sum() / flat.shape[-1]
    return var_loss.to(z.dtype), cov_loss.to(z.dtype), float(std.mean().detach())


class LatentJEPAModule(LatentModule):
    """Method 3: Action/Step-Conditioned Latent JEPA World Model.

    Pairs an online context encoder and a stop-grad EMA target encoder with a latent
    predictor P(z_t, a_t) -> z_hat_{t+1} regularized by VICReg to prevent collapse.
    Supports test-time latent scoring of candidate actions toward a goal embedding,
    and zero-initialized residual injection into the backbone stream.
    """

    def __init__(self, hidden_size: int, cfg: MethodConfig) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.ema_decay = cfg.jepa_ema_decay
        self.var_weight = cfg.jepa_vicreg_var_weight
        self.cov_weight = cfg.jepa_vicreg_cov_weight

        self.context_encoder = nn.Sequential(
            nn.RMSNorm(hidden_size),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

        self.predictor = nn.Sequential(
            nn.RMSNorm(hidden_size * 2),
            nn.Linear(hidden_size * 2, hidden_size * 2),
            nn.SiLU(),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        # Zero-init residual gate keeps base LLM output intact at step 0.
        self.alpha = nn.Parameter(torch.zeros(1))

    @torch.no_grad()
    def update_ema(self, decay: float | None = None) -> None:
        tau = self.ema_decay if decay is None else decay
        for p_target, p_online in zip(
            self.target_encoder.parameters(), self.context_encoder.parameters(), strict=True
        ):
            p_target.data.mul_(tau).add_(p_online.data, alpha=1.0 - tau)

    def predict_next_latent(self, z_ctx: torch.Tensor, action_emb: torch.Tensor) -> torch.Tensor:
        return self.predictor(torch.cat([z_ctx, action_emb], dim=-1))

    def score_candidates(
        self,
        z_state: torch.Tensor,
        candidate_actions: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> torch.Tensor:
        """Compute latent energy ||P(z_state, a_b) - z_goal||_2^2 for B candidate actions.

        z_state: (batch, d), candidate_actions: (batch, B, d), z_goal: (batch, d)
        Returns energies of shape (batch, B) where lower is better.
        """
        num_beams = candidate_actions.shape[1]
        z_exp = z_state.unsqueeze(1).expand(-1, num_beams, -1)
        z_pred = self.predict_next_latent(z_exp, candidate_actions)
        return (z_pred - z_goal.unsqueeze(1)).pow(2).mean(dim=-1)

    def forward(
        self,
        prelude_h: torch.Tensor,
        core_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        steps: int | None = None,
        **kwargs: object,
    ) -> LatentOutput:
        h0 = core_fn(prelude_h)
        z_ctx = self.context_encoder(h0)
        z_pred = self.predict_next_latent(z_ctx, prelude_h)
        refined = h0 + self.alpha * self.out_proj(z_pred)

        diag: dict[str, float] = {"jepa_alpha": float(self.alpha.detach().item())}
        if self.training and h0.shape[1] >= 2:
            with torch.no_grad():
                z_tgt = self.target_encoder(h0.detach())
            # Predict next-step target latent from current context + prelude anchor.
            pred_loss = F.smooth_l1_loss(z_pred[:, :-1, :], z_tgt[:, 1:, :])
            var_loss, cov_loss, std_mean = vicreg_regularization(z_ctx)
            aux_loss = pred_loss + self.var_weight * var_loss + self.cov_weight * cov_loss
            diag.update(
                {
                    "jepa_pred_loss": float(pred_loss.detach()),
                    "jepa_var_loss": float(var_loss.detach()),
                    "jepa_cov_loss": float(cov_loss.detach()),
                    "jepa_std_mean": std_mean,
                }
            )
        else:
            aux_loss = h0.new_zeros(())

        return LatentOutput(hidden_states=refined, aux_loss=aux_loss, diagnostics=diag)
