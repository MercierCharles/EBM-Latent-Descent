from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class LatentOutput:
    """Standard return contract for every plugged-in latent compute module."""

    hidden_states: torch.Tensor
    aux_loss: torch.Tensor
    diagnostics: dict[str, float] = field(default_factory=dict)


class LatentModule(nn.Module):
    """Base interface shared by baseline, EBM, Flow Matching, JEPA, and Selective Loop."""

    def forward(
        self,
        prelude_h: torch.Tensor,
        core_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        steps: int | None = None,
        **kwargs: object,
    ) -> LatentOutput:
        raise NotImplementedError
