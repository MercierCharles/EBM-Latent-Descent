from __future__ import annotations

from collections.abc import Callable

import torch

from latent_posttrain.methods.base import LatentModule, LatentOutput


class BaselineModule(LatentModule):
    """B0 baseline: single standard pass through the pretrained Core (T=1)."""

    def forward(
        self,
        prelude_h: torch.Tensor,
        core_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        steps: int | None = None,
        **kwargs: object,
    ) -> LatentOutput:
        h = core_fn(prelude_h)
        zero = h.new_zeros(())
        return LatentOutput(
            hidden_states=h,
            aux_loss=zero,
            diagnostics={"steps": 1.0},
        )
