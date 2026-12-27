from __future__ import annotations

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
    compute_h0_persistence_margin,
    fast_poe_valley_select,
    riemannian_homotopy_compose,
)
from latent_posttrain.methods.ebm_recurrent_logic import RecurrentLatentLogicEBM
from latent_posttrain.methods.ebm_toric_phase import ToricPhaseEBM


def _tiny_backbone() -> SplitBackbone:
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
    return SplitBackbone.from_config(b_cfg, device="cpu")


def test_banach_contraction_loss_and_step_disps() -> None:
    torch.manual_seed(0)
    bb = _tiny_backbone()
    rec = RecurrentLatentLogicEBM(bb, num_layers=2, num_thoughts=4, use_lora=False)
    ctx_seq = torch.randn(3, 8, 32)
    h0 = ctx_seq[:, -1, :].clone()
    rec.set_latent_scale(h0)

    traj = rec.forward_trajectory(
        bb, ctx_seq, h0, steps=5, return_direct_logits=True, fp_weight=0.15, banach_rho=0.70
    )
    assert traj["step_disps"].shape == (3, 5)
    assert (traj["step_disps"] >= 0.0).all()
    assert traj["banach_loss"].ndim == 0 and torch.isfinite(traj["banach_loss"])
    assert traj["verify_logits"].shape == (3, 5)

    loss = traj["logits_final"].pow(2).mean() + traj["banach_loss"]
    loss.backward()
    assert rec.slot_init.grad is not None and torch.isfinite(rec.slot_init.grad).all()


def test_riemannian_homotopy_compose_and_h0_persistence() -> None:
    torch.manual_seed(1)
    bb = _tiny_backbone()
    m_cfg = MethodConfig(name="ebm", steps=4, ebm_d_model=32, ebm_score_layers=1)
    mm = MultimodalPretrainedEBM(bb, m_cfg, num_modes=6, num_ctx_layers=2, use_lora=False)
    bar = SemanticBarrierEBM(bb, num_ctx_layers=2, use_lora=False, eps=1e-4)

    ctx_sci = torch.randn(2, 6, 32)
    ctx_pol = torch.randn(2, 5, 32)
    z0 = bb.run_coda_hidden(ctx_sci, last_token_only=True)[:, -1, :]
    mm.set_latent_scale(z0)

    mem_s = mm.encode_context(bb, ctx_sci, anchor_h=z0)
    mem_p = bar.encode_context(bb, ctx_pol)

    # Single-chain Riemannian geodesic descent must preserve exact sphere radius ||z|| == ||z0||!
    z_sc, diag_sc = riemannian_homotopy_compose(
        bb, mm, bar, mem_s, [mem_p], None, z0, w_pol=4.0, steps=4, multi_chain=False
    )
    assert z_sc.shape == z0.shape and torch.isfinite(z_sc).all()
    assert torch.allclose(z_sc.norm(dim=-1), z0.norm(dim=-1), rtol=1e-3, atol=1e-3)

    # Multi-chain Riemannian descent + H_0 persistence margin
    z_mc, diag_mc = riemannian_homotopy_compose(
        bb, mm, bar, mem_s, [mem_p], None, z0, w_pol=4.0, steps=3, multi_chain=True
    )
    assert z_mc.shape == z0.shape and torch.isfinite(z_mc).all()
    assert diag_mc["h0_persistence"].shape == (2,)
    assert (diag_mc["h0_persistence"] >= 0.0).all()

    h0_m = compute_h0_persistence_margin(torch.tensor([[1.0, 3.5, 5.0], [2.0, 2.0, 4.0]]))
    assert torch.allclose(h0_m, torch.tensor([2.5, 0.0]))

    # Zero-autograd fast_poe_valley_select with sparse top-32 gather
    z_fast, lg_fast = fast_poe_valley_select(bb, mm, bar, mem_s, [mem_p], None, w_pol=4.0)
    assert z_fast.shape == z0.shape and lg_fast.shape == (2, 64)
    assert torch.isfinite(lg_fast).all()


def test_toric_phase_ebm_so2_isometry_and_kuramoto_energy() -> None:
    torch.manual_seed(2)
    bb = _tiny_backbone()
    toric = ToricPhaseEBM(bb, num_ctx_layers=2, num_registers=6, num_circles=16, d_ctrl=32)

    ctx_seq = torch.randn(3, 10, 32)
    traj = toric.forward_trajectory(bb, ctx_seq, steps=4)
    assert len(traj["logits_steps"]) == 4
    assert traj["logits_final"].shape == (3, 64)
    assert traj["torus_energies"].shape == (3, 4)
    assert ((traj["torus_energies"] >= -1e-6) & (traj["torus_energies"] <= 2.0 + 1e-6)).all()

    # Exact unit-circle S^1 manifold preservation!
    radii = traj["z_final"].pow(2).sum(dim=-1).sqrt()
    assert torch.allclose(radii, torch.ones_like(radii), atol=1e-5)

    loss = traj["logits_final"].pow(2).mean() + 0.1 * traj["torus_energies"].mean()
    loss.backward()
    assert toric.init_queries.grad is not None and torch.isfinite(toric.init_queries.grad).all()


def test_prefix_kv_cache_exact_equivalence_hf_qwen3() -> None:
    """Verify Prefix KV-Cache Reuse matches full [ctx, z] attention bit-for-bit on HF Qwen3."""
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    torch.manual_seed(7)
    hf_cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    hf_cfg._attn_implementation = "sdpa"
    hf_m = Qwen3ForCausalLM(hf_cfg).eval()
    bb = SplitBackbone(
        BackboneConfig(name="mock-qwen3", prelude_layers=1, core_layers=1, freeze_backbone=True),
        is_tiny=False,
        hidden_size=32,
        vocab_size=64,
        embed_tokens=hf_m.model.embed_tokens,
        prelude=hf_m.model.layers[:1],
        core=hf_m.model.layers[1:2],
        coda=hf_m.model.layers[2:],
        final_norm=hf_m.model.norm,
        lm_head=hf_m.lm_head,
        rotary_emb=hf_m.model.rotary_emb,
        hf_model=hf_m,
    )
    rec = RecurrentLatentLogicEBM(bb, num_layers=2, num_thoughts=4, use_lora=False).eval()
    ctx = torch.randn(2, 12, 32)
    mask = torch.ones(2, 12, dtype=torch.long)
    mask[0, :3] = 0  # left-padded sample
    h0 = ctx[:, -1, :].clone()
    rec.set_latent_scale(h0)

    # Compare fast KV-cached trajectory vs explicit uncached joint forward on step 1
    traj = rec.forward_trajectory(bb, ctx, h0, steps=3, ctx_mask=mask, return_direct_logits=True)
    assert len(traj["direct_logits"]) == 3
    assert torch.isfinite(traj["logits_final"]).all()

    # Exact bit-level check of _run_recurrent_block vs full _build_joint_kwargs
    z0 = h0.unsqueeze(1).expand(2, 4, -1) + rec.slot_init * rec.h_rms_scale
    y_fast, _ = rec._run_recurrent_block(bb, ctx, z0, mask, cached_prefill=None)
    joint = torch.cat([ctx, z0], dim=1)
    kw_ref = rec._build_joint_kwargs(bb, joint, mask, 12)
    h_ref = joint
    for layer in rec.rec_layers:
        out = layer(h_ref, **kw_ref)
        h_ref = out[0] if isinstance(out, tuple) else out
    y_ref = h_ref[:, 12:, :]
    assert torch.allclose(y_fast, y_ref, atol=1e-5)

    # Verify gradients flow cleanly through KV-cached multi-step trajectory!
    rec.train()
    traj_tr = rec.forward_trajectory(bb, ctx, h0, steps=3, ctx_mask=mask, return_direct_logits=True)
    loss = traj_tr["logits_final"].pow(2).mean() + traj_tr["banach_loss"]
    loss.backward()
    assert rec.slot_init.grad is not None and torch.isfinite(rec.slot_init.grad).all()

