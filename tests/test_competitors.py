from __future__ import annotations

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig
from latent_posttrain.methods.competitors import (
    LoopedTransformerCoda,
    LoRACodaBaseline,
    PauseTokenCoda,
)


def test_competitor_baselines_shapes_and_gradients() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")
    bb = SplitBackbone.from_config(
        BackboneConfig(
            name="tiny",
            prelude_layers=2,
            core_layers=2,
            freeze_backbone=True,
            tiny_vocab_size=64,
            tiny_hidden_size=32,
            tiny_num_layers=6,
            tiny_num_heads=4,
        ),
        device=device,
    )
    h_seq = torch.randn(3, 8, 32)
    h0 = h_seq[:, -1, :].clone()

    # B0: LoRACodaBaseline
    b0 = LoRACodaBaseline(bb).move_to_device(device)
    lg0 = b0.forward_logits(bb, h_seq)
    assert lg0.shape == (3, 64) and torch.isfinite(lg0).all()
    lg0.sum().backward()

    # B1: PauseTokenCoda
    b1 = PauseTokenCoda(bb, num_pause=4).move_to_device(device)
    b1.set_latent_scale(h0)
    lg1 = b1.forward_logits(bb, h_seq)
    assert lg1.shape == (3, 64) and torch.isfinite(lg1).all()
    lg1.sum().backward()
    assert b1.pause_tokens.grad is not None and torch.isfinite(b1.pause_tokens.grad).all()

    # B2: LoopedTransformerCoda
    b2 = LoopedTransformerCoda(bb, num_layers=2, num_thoughts=4).move_to_device(device)
    b2.set_latent_scale(h0)
    traj = b2.forward_logits_trajectory(bb, h_seq, steps=3)
    assert len(traj) == 3 and traj[-1].shape == (3, 64) and torch.isfinite(traj[-1]).all()
    traj[-1].sum().backward()
    assert b2.slot_init.grad is not None and torch.isfinite(b2.slot_init.grad).all()
