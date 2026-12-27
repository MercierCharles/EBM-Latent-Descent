from __future__ import annotations

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.methods import (
    METHOD_NAMES,
    EnergyBasedLatentModule,
    LatentFlowMatchingModule,
    LatentJEPAModule,
    TokenSelectiveLoopModule,
    build_method,
)


def _tiny_backbone() -> SplitBackbone:
    torch.manual_seed(0)
    return SplitBackbone.from_config(BackboneConfig(name="tiny", freeze_backbone=True))


def test_zero_init_identity_matches_baseline() -> None:
    """At step 0 / init, Flow, JEPA, Loop (T=1), and EBM (K=0) must match B0 identically."""
    backbone = _tiny_backbone()
    input_ids = torch.randint(0, backbone.vocab_size, (2, 16))
    base = build_method(backbone.hidden_size, MethodConfig(name="baseline"))
    base.eval()

    with torch.no_grad():
        ref = backbone.forward_with_module(input_ids, base, steps=1).logits

        for name, steps in [("ebm", 0), ("flow", 4), ("jepa", 1), ("loop", 1)]:
            mod = build_method(backbone.hidden_size, MethodConfig(name=name, steps=steps))
            mod.eval()
            out = backbone.forward_with_module(input_ids, mod, steps=steps).logits
            max_diff = float((out - ref).abs().max())
            assert max_diff < 1e-6, f"{name} failed zero-init identity: max_diff={max_diff}"


def test_ebm_descent_lowers_energy_within_epsilon_ball() -> None:
    backbone = _tiny_backbone()
    input_ids = torch.randint(0, backbone.vocab_size, (2, 12))
    cfg = MethodConfig(name="ebm", steps=8, ebm_step_size=0.2, ebm_epsilon=0.5)
    ebm = EnergyBasedLatentModule(backbone.hidden_size, cfg)
    ebm.eval()

    with torch.no_grad():
        p = backbone.run_prelude(input_ids)
        h0 = backbone.run_core(p)
        refined, diag = ebm.refine(p, h0, steps=8)

    assert diag["ebm_energy_end"] < diag["ebm_energy_start"]
    max_token_shift = float((refined - h0).norm(dim=-1).max())
    assert max_token_shift <= cfg.ebm_epsilon + 1e-4


def test_ebm_cross_attn_dsm_and_unrolled_descent() -> None:
    backbone = _tiny_backbone()
    input_ids = torch.randint(0, backbone.vocab_size, (2, 10))
    cfg = MethodConfig(
        name="ebm",
        steps=4,
        ebm_step_size=0.2,
        ebm_epsilon=0.8,
        ebm_d_model=32,
        ebm_num_heads=4,
        ebm_ctx_layers=1,
        ebm_score_layers=1,
    )
    ebm = EnergyBasedLatentModule(backbone.hidden_size, cfg)
    ebm.train()

    with torch.no_grad():
        ctx_seq = backbone.run_core(backbone.run_prelude(input_ids))
    h0 = ctx_seq[:, -1, :]
    h_pos = h0 + 0.5 * torch.randn_like(h0)
    ebm.set_latent_scale(h0)

    ctx_mem, ctx_pool = ebm.encode_context(ctx_seq)
    dsm_loss, dsm_diag = ebm.compute_dsm_loss(ctx_mem, ctx_pool, h0, h_pos)
    assert torch.isfinite(dsm_loss)
    assert "ebm_score_cos" in dsm_diag

    refined, diag = ebm.refine_from_mem(
        ctx_mem, ctx_pool, h0, steps=3, epsilon=0.5, relative_eps=True, create_graph=True
    )
    loss = dsm_loss + refined.pow(2).mean()
    loss.backward()
    assert ebm.h_in.weight.grad is not None
    assert torch.isfinite(ebm.h_in.weight.grad).all()
    assert diag["ebm_steps"] == 3.0


def test_pretrained_ebm_zero_init_identity_and_grads() -> None:
    from latent_posttrain.methods.ebm_pretrained import PretrainedEnergyModule

    backbone = _tiny_backbone()
    input_ids = torch.randint(0, backbone.vocab_size, (2, 10))
    cfg = MethodConfig(name="ebm", steps=4, ebm_step_size=0.25, ebm_epsilon=1.0, ebm_d_model=32)
    ebm = PretrainedEnergyModule(backbone, cfg, num_ctx_layers=2, xattn_gamma=1.0)
    ebm.eval()

    with torch.no_grad():
        ctx_seq = backbone.run_core(backbone.run_prelude(input_ids))
    h0 = ctx_seq[:, -1, :]
    ebm.set_latent_scale(h0)
    mem = ebm.encode_context(backbone, ctx_seq)
    h_ref, _ = ebm.refine_from_mem(mem, h0, steps=4, create_graph=False)
    # Zero-init identity must hold for K=4 before any training.
    assert float((h_ref.detach() - h0).abs().max()) < 1e-5

    ebm.train()
    mem_tr = ebm.encode_context(backbone, ctx_seq)
    h_pos = h0 + 0.5 * torch.randn_like(h0)
    dsm_loss, _ = ebm.compute_dsm_loss(mem_tr, h0, h_pos)
    h_k, _ = ebm.refine_from_mem(mem_tr, h0, steps=3, create_graph=True)
    loss = dsm_loss + h_k.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert ebm.mu_proj[-1].weight.grad is not None
    assert torch.isfinite(ebm.mu_proj[-1].weight.grad).all()


def test_lora_linear_zero_init_and_grad() -> None:
    from latent_posttrain.methods.ebm_pretrained import _LoRALinear

    base = torch.nn.Linear(32, 16, bias=False)
    x = torch.randn(4, 32)
    ref = base(x).detach()
    lora = _LoRALinear(base, rank=4, alpha=8.0)
    # Zero-init B must match base exactly.
    assert float((lora(x).detach() - ref).abs().max()) < 1e-6
    lora(x).pow(2).mean().backward()
    assert base.weight.grad is None
    assert lora.lora_b.grad is not None
    assert torch.isfinite(lora.lora_b.grad).all()


def test_factor_graph_ebm_zero_init_and_multihop_grads() -> None:
    from latent_posttrain.methods.ebm_factor import FactorGraphEnergyModule

    backbone = _tiny_backbone()
    cfg = MethodConfig(name="ebm", steps=6, ebm_step_size=0.3, ebm_epsilon=1.5)
    ebm = FactorGraphEnergyModule(backbone.hidden_size, cfg, d_z=32, d_seg=32, seg_layers=1)
    ebm.eval()

    bsz, dim = 2, backbone.hidden_size
    init_e = torch.randn(bsz, 6, dim)
    init_m = torch.ones(bsz, 6, dtype=torch.bool)
    step_e = torch.randn(bsz, 3, 5, dim)
    step_m = torch.ones(bsz, 3, 5, dtype=torch.bool)
    q_e = torch.randn(bsz, 4, dim)
    q_m = torch.ones(bsz, 4, dtype=torch.bool)
    h0 = torch.randn(bsz, dim)
    ebm.set_latent_scale(h0)

    clauses = ebm.encode_clauses(init_e, init_m, step_e, step_m, q_e, q_m)
    h_ref, _ = ebm.refine(clauses, h0, steps=6, create_graph=False)
    assert float((h_ref.detach() - h0).abs().max()) < 1e-5

    ebm.train()
    clauses_tr = ebm.encode_clauses(init_e, init_m, step_e, step_m, q_e, q_m)
    h_k, _ = ebm.refine(clauses_tr, h0, steps=4, create_graph=True)
    loss = h_k.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert ebm.omega_read[-1].weight.grad is not None
    assert torch.isfinite(ebm.omega_read[-1].weight.grad).all()


def test_pretrained_factor_graph_ebm_zero_init_and_descent() -> None:
    from latent_posttrain.methods.ebm_pretrained_factor import PretrainedFactorGraphEBM

    backbone = _tiny_backbone()
    cfg = MethodConfig(name="ebm", steps=4, ebm_step_size=0.35, ebm_epsilon=1.5)
    ebm = PretrainedFactorGraphEBM(backbone, cfg, step_layers=1, read_layers=1)
    ebm.eval()

    bsz, dim = 2, backbone.hidden_size
    init_h = torch.randn(bsz, 5, dim)
    init_m = torch.ones(bsz, 5, dtype=torch.bool)
    step_h = torch.randn(bsz, 2, 4, dim)
    step_m = torch.ones(bsz, 2, 4, dtype=torch.bool)
    q_h = torch.randn(bsz, 3, dim)
    q_m = torch.ones(bsz, 3, dtype=torch.bool)
    h0 = torch.randn(bsz, dim)
    ebm.set_latent_scale(h0)

    h_ref, diag = ebm.refine(backbone, init_h, init_m, step_h, step_m, q_h, q_m, h0, steps=4)
    assert float((h_ref.detach() - h0).abs().max()) < 1e-5
    assert diag["ebm_energy_end"] <= diag["ebm_energy_start"] + 1e-4

    ebm.train()
    h_eq = ebm.forward_equilibrium(backbone, init_h, init_m, step_h, step_m, q_h, q_m, h0)
    loss = h_eq.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert ebm.read_proj[-1].weight.grad is not None
    assert torch.isfinite(ebm.read_proj[-1].weight.grad).all()


def test_flow_matching_gradients_and_ode_steps() -> None:
    backbone = _tiny_backbone()
    input_ids = torch.randint(0, backbone.vocab_size, (2, 10))
    mod = LatentFlowMatchingModule(backbone.hidden_size, MethodConfig(name="flow", steps=4))
    mod.train()

    out = backbone.forward_with_module(input_ids, mod, steps=4)
    loss = out.logits.pow(2).mean() + out.aux_loss
    loss.backward()
    assert mod.alpha.grad is not None
    assert torch.isfinite(loss)

    mod.eval()
    with torch.no_grad():
        for n_steps in (1, 2, 4, 8):
            ev = backbone.forward_with_module(input_ids, mod, steps=n_steps)
            assert ev.diagnostics["flow_steps"] == float(n_steps)


def test_jepa_ema_and_candidate_scoring() -> None:
    backbone = _tiny_backbone()
    input_ids = torch.randint(0, backbone.vocab_size, (2, 12))
    jepa = LatentJEPAModule(backbone.hidden_size, MethodConfig(name="jepa"))
    jepa.train()

    out = backbone.forward_with_module(input_ids, jepa)
    assert torch.isfinite(out.aux_loss)
    assert out.diagnostics["jepa_std_mean"] > 0.0
    out.aux_loss.backward()

    # Target encoder must never accumulate gradients.
    for p in jepa.target_encoder.parameters():
        assert p.grad is None

    before = next(jepa.target_encoder.parameters()).clone()
    with torch.no_grad():
        for p in jepa.context_encoder.parameters():
            p.add_(0.5)
    jepa.update_ema(decay=0.5)
    after = next(jepa.target_encoder.parameters())
    assert not torch.allclose(before, after)

    # Candidate scoring returns (batch, B) finite energies.
    z_state = torch.randn(2, backbone.hidden_size)
    actions = torch.randn(2, 5, backbone.hidden_size)
    z_goal = torch.randn(2, backbone.hidden_size)
    energies = jepa.score_candidates(z_state, actions, z_goal)
    assert energies.shape == (2, 5)
    assert torch.isfinite(energies).all()


def test_selective_loop_routing_and_naive_ablation() -> None:
    backbone = _tiny_backbone()
    input_ids = torch.randint(0, backbone.vocab_size, (2, 16))

    # Selective top-25% routing + input injection
    sel = TokenSelectiveLoopModule(
        backbone.hidden_size,
        MethodConfig(
            name="loop",
            steps=4,
            loop_top_k_ratio=0.25,
            loop_use_input_injection=True,
            loop_bptt_steps=2,
        ),
    )
    sel.train()
    out = backbone.forward_with_module(input_ids, sel, steps=4)
    assert abs(out.diagnostics["loop_selected_ratio"] - 0.25) < 1e-6
    (out.logits.pow(2).mean() + out.aux_loss).backward()
    assert sel.router.weight.grad is not None

    # B1 naive loop ablation (no input injection)
    naive = TokenSelectiveLoopModule(
        backbone.hidden_size,
        MethodConfig(name="loop", steps=3, loop_top_k_ratio=1.0, loop_use_input_injection=False),
    )
    naive.eval()
    with torch.no_grad():
        out_b1 = backbone.forward_with_module(input_ids, naive, steps=3)
    assert out_b1.diagnostics["loop_selected_ratio"] == 1.0
    assert out_b1.diagnostics["loop_steps"] == 3.0


def test_all_registered_methods_build_cleanly() -> None:
    for name in METHOD_NAMES:
        mod = build_method(32, MethodConfig(name=name))
        assert mod is not None
