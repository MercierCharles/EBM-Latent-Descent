from __future__ import annotations

from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.base import LatentModule, LatentOutput
from latent_posttrain.methods.baseline import BaselineModule
from latent_posttrain.methods.ebm import EnergyBasedLatentModule
from latent_posttrain.methods.flow import LatentFlowMatchingModule
from latent_posttrain.methods.jepa import LatentJEPAModule
from latent_posttrain.methods.loop import TokenSelectiveLoopModule

METHOD_NAMES = ("baseline", "ebm", "flow", "jepa", "loop")


def build_method(hidden_size: int, cfg: MethodConfig) -> LatentModule:
    if cfg.name == "baseline":
        return BaselineModule()
    if cfg.name == "ebm":
        return EnergyBasedLatentModule(hidden_size, cfg)
    if cfg.name == "flow":
        return LatentFlowMatchingModule(hidden_size, cfg)
    if cfg.name == "jepa":
        return LatentJEPAModule(hidden_size, cfg)
    if cfg.name == "loop":
        return TokenSelectiveLoopModule(hidden_size, cfg)
    raise ValueError(f"Unknown method {cfg.name!r}. Expected one of: {METHOD_NAMES}")


__all__ = [
    "METHOD_NAMES",
    "BaselineModule",
    "EnergyBasedLatentModule",
    "LatentFlowMatchingModule",
    "LatentJEPAModule",
    "LatentModule",
    "LatentOutput",
    "TokenSelectiveLoopModule",
    "build_method",
]
