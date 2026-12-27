"""Smoke test for MultiSlotEnergyModule: shapes, finite gradients, zero-init identity."""

from __future__ import annotations

import torch

from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.ebm_slots import MultiSlotEnergyModule


def test_multislot_shapes() -> None:
    """Verify slot init, energy, refine, and aggregate produce correct shapes."""
    hidden_size = 64
    cfg = MethodConfig(name="ebm", ebm_d_model=64, ebm_num_heads=4)
    ebm = MultiSlotEnergyModule(hidden_size, cfg, num_slots=4).to(dtype=torch.float32)

    bsz = 3
    h0 = torch.randn(bsz, hidden_size)
    ctx = torch.randn(bsz, 10, hidden_size)
    ctx_mask = torch.ones(bsz, 10, dtype=torch.bool)

    ebm.set_latent_scale(h0)
    ctx_mem, ctx_pool = ebm.encode_context(ctx, ctx_mask=ctx_mask)

    # Slot init.
    slots = ebm.init_slots(h0)
    assert slots.shape == (bsz, 4, hidden_size), f"slots shape: {slots.shape}"

    # Energy.
    e = ebm.energy_slots(ctx_mem, ctx_pool, slots, ctx_mask=ctx_mask)
    assert e.shape == (bsz,), f"energy shape: {e.shape}"
    assert torch.isfinite(e).all(), "energy not finite"

    # Refine.
    agg, diag = ebm.refine_slots(
        ctx_mem, ctx_pool, h0, steps=3, step_size=0.1, epsilon=0.5, ctx_mask=ctx_mask
    )
    assert agg.shape == (bsz, hidden_size), f"agg shape: {agg.shape}"
    assert torch.isfinite(agg).all(), "agg not finite"
    assert diag["ebm_steps"] == 3.0

    # Refine with intermediate.
    agg2, diag2, h_int = ebm.refine_slots(
        ctx_mem,
        ctx_pool,
        h0,
        steps=3,
        step_size=0.1,
        epsilon=0.5,
        ctx_mask=ctx_mask,
        return_intermediate=True,
    )
    assert h_int.shape == (3, bsz, 4, hidden_size), f"h_int shape: {h_int.shape}"

    # Gradient flow (create_graph=True for unrolled training).
    agg3, _, _ = ebm.refine_slots(
        ctx_mem,
        ctx_pool,
        h0,
        steps=2,
        step_size=0.1,
        epsilon=0.5,
        ctx_mask=ctx_mask,
        create_graph=True,
        return_intermediate=True,
    )
    loss = agg3.pow(2).mean()
    loss.backward()
    n_grad = sum(1 for p in ebm.parameters() if p.grad is not None)
    assert n_grad > 0, "no gradients flowed"


def test_multislot_zero_init_identity() -> None:
    """At K=0, aggregate should be close to h0 (residual connection)."""
    hidden_size = 64
    cfg = MethodConfig(name="ebm", ebm_d_model=64, ebm_num_heads=4)
    ebm = MultiSlotEnergyModule(hidden_size, cfg, num_slots=4).to(dtype=torch.float32)

    bsz = 2
    h0 = torch.randn(bsz, hidden_size)
    ctx = torch.randn(bsz, 10, hidden_size)

    ebm.set_latent_scale(h0)
    ctx_mem, ctx_pool = ebm.encode_context(ctx)

    agg, _ = ebm.refine_slots(ctx_mem, ctx_pool, h0, steps=0)
    # Aggregate has a residual connection to slot 0 (= h0 + slot_init[0]).
    # With small slot_init (~0.02 std), agg should be close to h0.
    diff = (agg - h0).norm(dim=-1).mean()
    h0_norm = h0.norm(dim=-1).mean()
    rel_diff = (diff / h0_norm).item()
    assert rel_diff < 0.5, f"K=0 aggregate too far from h0: rel_diff={rel_diff:.4f}"
