from __future__ import annotations

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
)


def test_multimodal_pretrained_ebm_shapes_and_energy_descent() -> None:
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
    m_cfg = MethodConfig(
        name="ebm",
        steps=4,
        ebm_d_model=32,
        ebm_num_heads=4,
        ebm_score_layers=1,
        ebm_dropout=0.0,
        ebm_step_size=0.05,
        ebm_epsilon=1.0,
    )
    ebm = MultimodalPretrainedEBM(
        bb, m_cfg, num_modes=6, valley_sep=5.0, num_ctx_layers=2, use_lora=False
    ).move_to_device(device)

    ctx_seq = torch.randn(4, 8, 32)
    z0 = bb.run_coda_hidden(ctx_seq, last_token_only=True)[:, -1, :]
    ebm.set_latent_scale(z0)

    mem = ebm.encode_context(bb, ctx_seq, anchor_h=z0)
    assert mem["mus"].shape == (4, 6, 32)
    assert mem["log_q"].shape == (4, 6)
    assert mem["top_ids"].shape == (4, 6)
    assert torch.allclose(mem["log_q"].exp().sum(dim=-1), torch.ones(4), atol=1e-5)

    # Verify exact nat calibration: deepest valley has lowest energy.
    e_mus = ebm.energy_from_mem(mem, mem["mus"] * ebm.h_rms_scale)
    assert torch.equal(e_mus.argmin(dim=-1), mem["log_q"].argmax(dim=-1))

    # Single-chain and multi-chain descent both produce finite tensors and drop energy.
    h1, info1 = ebm.refine_from_mem(mem, z0, steps=4, multi_chain=False, create_graph=True)
    assert h1.shape == (4, 32)
    assert torch.isfinite(h1).all()
    assert info1["ebm_energy_end"] <= info1["ebm_energy_start"] + 1e-4
    h1.sum().backward()
    assert (
        ebm.valley_proj[-1].weight.grad is not None
        and torch.isfinite(ebm.valley_proj[-1].weight.grad).all()
    )

    h_mc, info_mc = ebm.refine_from_mem(mem, z0, steps=4, multi_chain=True, create_graph=False)
    assert h_mc.shape == (4, 32)
    assert torch.isfinite(h_mc).all()
    assert info_mc["ebm_energy_end"] <= info_mc["ebm_energy_start"] + 1e-4

    # Verify SemanticBarrierEBM computes non-negative nat energy with finite gradient w.r.t. z.
    barrier = SemanticBarrierEBM(bb, num_ctx_layers=2, use_lora=False).move_to_device(device)
    pmem = barrier.encode_context(bb, ctx_seq)
    z_var = z0.detach().clone().requires_grad_(True)
    e_pol = barrier.energy_from_mem(bb, pmem, z_var)
    assert e_pol.shape == (4,)
    assert torch.isfinite(e_pol).all() and (e_pol >= 0.0).all()
    (gz,) = torch.autograd.grad(e_pol.sum(), z_var)
    assert torch.isfinite(gz).all()
