from __future__ import annotations

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig
from latent_posttrain.methods.ebm_recurrent_logic import RecurrentLatentLogicEBM


def test_recurrent_latent_logic_ebm_shapes_and_gradients() -> None:
    torch.manual_seed(0)
    device = torch.device("cpu")
    b_cfg = BackboneConfig(
        name="tiny",
        prelude_layers=2,
        core_layers=2,
        freeze_backbone=True,
        tiny_vocab_size=64,
        tiny_hidden_size=32,
        tiny_num_layers=6,
        tiny_num_heads=4,
    )
    bb = SplitBackbone.from_config(b_cfg, device=device)
    model = RecurrentLatentLogicEBM(
        bb, num_layers=2, num_thoughts=4, use_lora=False
    ).move_to_device(device)

    ctx_seq = torch.randn(3, 10, 32)
    h0 = ctx_seq[:, -1, :].clone()
    model.set_latent_scale(h0)

    # Zero-init readout -> exact identity at initialization for every T!
    traj = model.forward_trajectory(bb, ctx_seq, h0, steps=4)
    assert len(traj["h_steps"]) == 4
    assert traj["h_final"].shape == (3, 32)
    assert torch.allclose(traj["h_final"], h0, atol=1e-5)
    assert traj["fp_energies"].shape == (3, 4)
    assert traj["verify_energies"].shape == (3, 4)
    assert (traj["total_energies"] >= 0.0).all()

    loss = traj["h_final"].pow(2).mean() + traj["total_energies"].mean()
    loss.backward()
    assert model.slot_init.grad is not None and torch.isfinite(model.slot_init.grad).all()
    assert model.readout_proj[-1].weight.grad is not None
    assert torch.isfinite(model.readout_proj[-1].weight.grad).all()

    # Also verify direct_logits mode (fast rec_norm -> lm_head readout).
    traj_d = model.forward_trajectory(bb, ctx_seq, h0, steps=3, return_direct_logits=True)
    assert len(traj_d["direct_logits"]) == 3
    assert traj_d["logits_final"].shape == (3, 64) and torch.isfinite(traj_d["logits_final"]).all()

    # Verify CODI slot_logits mode + sinusoidal step embedding.
    model_s = RecurrentLatentLogicEBM(
        bb, num_layers=2, num_thoughts=6, use_lora=False, use_step_emb=True
    ).move_to_device(device)
    model_s.set_latent_scale(h0)
    traj_s = model_s.forward_trajectory(bb, ctx_seq, h0, steps=3, return_slot_logits=True)
    assert len(traj_s["slot_logits"]) == 3
    assert traj_s["slot_logits"][-1].shape == (3, 6, 64)
    assert traj_s["logits_final"].shape == (3, 64)
    loss_s = traj_s["slot_logits"][-1].pow(2).mean()
    loss_s.backward()
    assert model_s.step_proj is not None and model_s.step_proj.weight.grad is not None
