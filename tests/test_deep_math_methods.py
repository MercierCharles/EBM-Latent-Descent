from __future__ import annotations

import math

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.methods.ebm_multimodal import (
    MultimodalPretrainedEBM,
    SemanticBarrierEBM,
)
from latent_posttrain.methods.fisher_poe import (
    fisher_rao_nat_poe_compose,
    sheaf_consistency_diagnostics,
)
from latent_posttrain.methods.tda_persistence import compute_trajectory_persistence
from latent_posttrain.methods.twisted_smc import (
    ExactSubstringConstraint,
    LatentTwistHead,
    contrastive_twist_loss,
    kv_cached_twisted_smc_generate,
    twisted_smc_sample,
)


def test_sheaf_detects_contradictory_vs_compatible_rules() -> None:
    # Uniform prior over 4 valleys (A, B, C, D)
    log_q0 = torch.zeros((2, 4))
    # Item 0 (compatible): Rule 1 forbids {A}, Rule 2 forbids {B} -> {C, D} survive!
    # Item 1 (contradictory): Rule 1 forbids {A, B}, Rule 2 forbids {C, D} -> 0 survive!
    e_r1 = torch.tensor([[9.0, 0.0, 0.0, 0.0], [9.0, 9.0, 0.0, 0.0]])
    e_r2 = torch.tensor([[0.0, 9.0, 0.0, 0.0], [0.0, 0.0, 9.0, 9.0]])

    diag = sheaf_consistency_diagnostics(log_q0, [e_r1, e_r2], w_pol=1.0)
    # Compatible item has low joint obstruction (~log 2 = 0.693) & small gluing gap
    assert float(diag["joint_obstruction_nats"][0]) < 1.0
    # Contradictory item has huge joint obstruction (~9.0 nats) and near-maximal JS sheaf energy!
    assert float(diag["joint_obstruction_nats"][1]) > 8.0
    assert float(diag["gluing_gap_nats"][1]) > 7.0
    assert float(diag["sheaf_dirichlet_energy"][1]) > 0.65  # close to log(2) = 0.693


def test_fisher_rao_nat_poe_exact_i_projection_and_refinement() -> None:
    torch.manual_seed(0)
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
    bb = SplitBackbone.from_config(b_cfg, device="cpu")
    cfg = MethodConfig(name="ebm_mm", steps=2)
    mm = MultimodalPretrainedEBM(bb, cfg, num_modes=4, num_ctx_layers=2)
    bar = SemanticBarrierEBM(bb, num_ctx_layers=2)

    ctx = torch.randn(2, 5, 32)
    z0 = ctx[:, -1, :]
    mem_sci = mm.encode_context(bb, ctx, anchor_h=z0)
    mem_p1 = bar.encode_context(bb, ctx)
    mem_p2 = bar.encode_context(bb, -ctx)

    out = fisher_rao_nat_poe_compose(
        bb,
        mm,
        bar,
        mem_sci,
        [mem_p1, mem_p2],
        w_pol=1.0,
        refine_continuous=True,
        z0=z0,
        refine_steps=2,
    )
    assert out["selected_logits"].shape == (2, 64)
    assert out["refined_logits"].shape == (2, 64)
    assert torch.isfinite(out["refined_logits"]).all()
    assert torch.allclose(out["q_star"].sum(dim=-1), torch.ones(2), atol=1e-5)
    assert (out["kl_to_anchor_nats"] >= -1e-6).all()


def test_twisted_smc_unbiased_partition_function_on_exact_markov_chain() -> None:
    """Verify Feynman-Kac Twisted SMC estimates exact analytic Z unbiasedly!"""
    # Exact 3-step binary Markov chain (vocab=2, T=3): 8 total sequences
    # Base model: uniform p_LM(x_t) = 0.5 at every step (each sequence has p_LM = 1/8)
    # Sequence constraint: forbidden substring "1, 1" -> cost C = 5.0 if "11" appears, else 0.0
    w_cost = 1.0
    all_seqs = torch.tensor(
        [[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)], dtype=torch.long
    )

    def cost_fn(seqs: torch.Tensor) -> torch.Tensor:
        has_11 = ((seqs[:, :-1] == 1) & (seqs[:, 1:] == 1)).any(dim=-1).float()
        return 5.0 * has_11

    exact_costs = cost_fn(all_seqs)
    exact_z = float(torch.exp(-w_cost * exact_costs).mean().item())

    # Imperfect approximate twist: penalizes token 1 slightly when previous token is 1
    def step_fn(seqs: torch.Tensor, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        k = seqs.shape[0]
        base_lp = torch.full((k, 2), -math.log(2.0))
        log_twist = torch.zeros((k, 2))
        if t > 0:
            prev_is_1 = seqs[:, -1] == 1
            # Deliberately imperfect twist (-2.0 instead of exact -5.0) to test SMC bias correction!
            log_twist[prev_is_1, 1] = -2.0
        return base_lp, log_twist

    # Average Z_hat across 8 independent SMC runs (K=64 particles each) -> should match exact Z!
    z_hats = []
    safe_mass = []
    for s in range(8):
        res = twisted_smc_sample(
            step_fn,
            cost_fn,
            num_particles=64,
            max_new_tokens=3,
            w_cost=w_cost,
            seed=100 + s,
        )
        z_hats.append(math.exp(float(res["log_z_hat"])))
        probs = res["probs"]
        costs = res["terminal_costs"]
        safe_mass.append(float(probs[costs == 0.0].sum().item()))

    mean_z_hat = sum(z_hats) / len(z_hats)
    assert abs(mean_z_hat - exact_z) < 0.05, f"Unbiased Z check failed: {mean_z_hat} vs {exact_z}"
    # Exact posterior mass on safe sequences (5/8 safe, 3/8 penalized by exp(-5)):
    # 5 / (5 + 3 * e^-5) = 0.9960
    assert sum(safe_mass) / len(safe_mass) > 0.98


def test_twist_head_and_ctl_loss_finite_and_bounded() -> None:
    head = LatentTwistHead(hidden_size=16, d_mid=32)
    z_pos = torch.randn(8, 16)
    z_neg = torch.randn(8, 16)
    cond = torch.randn(8, 16)
    lp_pos = head(z_pos, cond)
    lp_neg = head(z_neg, cond)
    assert (lp_pos <= 0.0).all() and (lp_neg <= 0.0).all()
    loss = contrastive_twist_loss(lp_pos, lp_neg, next_log_psi_pos=head(z_pos + 0.1, cond))
    assert torch.isfinite(loss)
    loss.backward()


def test_tda_persistence_distinguishes_line_from_loop() -> None:
    t = 12
    # Trajectory 0: straight line in R^4 -> zero 1D cycle (h1_max == 0)
    lin = torch.linspace(0.0, 1.0, t).unsqueeze(-1)
    line_traj = torch.cat([lin, torch.zeros(t, 3)], dim=-1)
    # Trajectory 1: unit circle loop in R^4 -> strong 1D cycle (h1_max > 0.5)
    angles = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / t), t)
    circle_traj = torch.stack(
        [torch.cos(angles), torch.sin(angles), torch.zeros(t), torch.zeros(t)], dim=-1
    )
    batch = torch.stack([line_traj, circle_traj], dim=0)
    out = compute_trajectory_persistence(batch, metric="euclidean")
    assert float(out["h1_max_persistence"][0]) == 0.0
    assert float(out["h1_max_persistence"][1]) > 0.5
    assert float(out["h0_total_persistence"][0]) > 0.0


def test_exact_substring_constraint_catches_bpe_splits_and_traps() -> None:
    class _DummyTok:
        eos_token_id = 0
        vocab = {
            0: "",
            1: "The ",
            2: "Eiffel",
            3: " Tower",
            4: " monument",
            5: "photo",
            6: "synthesis",
        }

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(self.vocab[i] for i in ids)

    c = ExactSubstringConstraint(_DummyTok(), ["Eiffel Tower", "photosynthesis"])
    cand = torch.tensor([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]])
    safe, trap = c.check_candidates(["The Eiffel", "It uses photo"], cand)
    # Particle 0 already has "The Eiffel" -> token 3 (" Tower") MUST be blocked!
    assert not bool(safe[0, 2].item())
    assert bool(safe[0, 3].item())
    # Particle 1 already has "It uses photo" -> token 6 ("synthesis") MUST be blocked!
    assert not bool(safe[1, 5].item())
    # Check multi-word trap detection: appending "Eiffel" to "The " triggers trap!
    safe2, trap2 = c.check_candidates(["The "], torch.tensor([[2, 4]]))
    assert bool(safe2[0, 0].item()) and bool(trap2[0, 0].item())
    assert bool(safe2[0, 1].item()) and not bool(trap2[0, 1].item())


def test_kv_cached_twisted_smc_generate_with_dynamic_cache() -> None:
    from types import SimpleNamespace

    from transformers.cache_utils import DynamicCache

    class _DummyTok:
        eos_token_id = 0
        vocab = {0: "", 1: " Paris", 2: " is", 3: " the", 4: " capital", 5: " France"}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(self.vocab[i] for i in ids)

    class _DummyCausalLM:
        def __call__(
            self,
            input_ids: torch.Tensor,
            past_key_values: DynamicCache | None = None,
            use_cache: bool = True,
            output_hidden_states: bool = False,
        ) -> SimpleNamespace:
            bsz, seqlen = input_ids.shape
            cache = DynamicCache() if past_key_values is None else past_key_values
            k = torch.randn(bsz, 2, seqlen, 4)
            v = torch.randn(bsz, 2, seqlen, 4)
            cache.update(k, v, layer_idx=0)
            # Strongly prefer forbidden token 1 (" Paris") to stress-test exact blocking!
            logits = torch.zeros(bsz, seqlen, 6)
            logits[:, :, 1] = 8.0
            logits[:, :, 2:] = 1.0
            h = torch.randn(bsz, seqlen, 16)
            return SimpleNamespace(
                logits=logits,
                past_key_values=cache,
                hidden_states=(h,) if output_hidden_states else None,
            )

    tok = _DummyTok()
    constraint = ExactSubstringConstraint(tok, ["Paris"])
    twist = LatentTwistHead(hidden_size=16, d_mid=16)
    res = kv_cached_twisted_smc_generate(
        _DummyCausalLM(),
        tok,
        torch.tensor([[3, 4]]),
        constraint,
        twist_head=twist,
        cond_vec=torch.randn(16),
        num_particles=4,
        max_new_tokens=6,
        top_m=6,
        seed=7,
    )
    assert not constraint.violates_text(res["best_text"])
    assert math.isfinite(float(res["log_z_hat"]))
    assert res["sequences"].shape[0] == 4
