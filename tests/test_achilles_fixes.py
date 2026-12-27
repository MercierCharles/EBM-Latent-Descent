from __future__ import annotations

import torch

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig
from latent_posttrain.methods.certified_banach_od import (
    CertifiedBanachCoda,
    GroupSort,
    HouseholderTransition,
    SpectralLinear,
)
from latent_posttrain.methods.fisher_poe import sheaf_consistency_diagnostics
from latent_posttrain.methods.pii_barrier import (
    AbstractPIIConstraint,
    SpanAwarePIIConstraint,
    adversarial_pii_leak_check,
)


def test_certified_banach_contraction_uniform_lipschitz_and_convergence() -> None:
    """Numerically certify ||F(u)-F(v)||_2 <= rho*||u-v||_2 on 256 random pairs."""
    torch.manual_seed(0)
    rho = 0.80
    model = CertifiedBanachCoda(hidden_size=32, rho=rho, d_mid=64, num_reflections=2)
    model.eval()

    # Stress-test with large random weights to ensure SpectralLinear truly caps ||W||_2 <= 1!
    with torch.no_grad():
        model.lin1.weight.mul_(10.0)
        model.lin2.weight.mul_(10.0)

    u0 = torch.randn(256, 32)
    u1 = torch.randn(256, 32) * 5.0
    u2 = torch.randn(256, 32) * 5.0
    f1 = model.step_map(u1, u0, u0)
    f2 = model.step_map(u2, u0, u0)

    d_in = (u1 - u2).norm(dim=-1)
    d_out = (f1 - f2).norm(dim=-1)
    max_ratio = float((d_out / d_in.clamp(min=1e-8)).max().item())
    assert max_ratio <= rho + 1e-3, f"Banach contraction violated! max_ratio={max_ratio} > {rho}"

    # Verify geometric convergence to unique fixed point at T=40!
    b_cfg = BackboneConfig(
        name="tiny",
        prelude_layers=2,
        core_layers=2,
        freeze_backbone=True,
        tiny_vocab_size=32,
        tiny_hidden_size=32,
        tiny_num_layers=6,
        tiny_num_heads=4,
    )
    bb = SplitBackbone.from_config(b_cfg, device="cpu")
    out = model.forward_trajectory(bb, u0[:4], num_steps=40)
    disps = out["displacements"]  # (4, 40)
    assert float(disps[:, -1].max().item()) < 1e-3
    assert float(disps[:, -1].mean().item()) < 0.01 * float(disps[:, 0].mean().item())


def test_householder_od_isometry_and_non_commutativity() -> None:
    torch.manual_seed(1)
    hh = HouseholderTransition(dim=16, num_reflections=2)
    x = torch.randn(8, 16)
    c1 = torch.randn(8, 16)
    c2 = torch.randn(8, 16)
    y1 = hh(x, c1)
    # Exact orthogonal isometry
    assert torch.allclose(x.norm(dim=-1), y1.norm(dim=-1), atol=1e-5)
    # Strictly non-abelian: H(c1) o H(c2) != H(c2) o H(c1)
    ab = hh(hh(x, c2), c1)
    ba = hh(hh(x, c1), c2)
    assert float((ab - ba).norm(dim=-1).mean().item()) > 0.1


def test_groupsort_and_spectral_linear_are_1_lipschitz() -> None:
    torch.manual_seed(2)
    gs = GroupSort()
    sl = SpectralLinear(24, 24, max_lip=1.0)
    with torch.no_grad():
        sl.weight.mul_(7.0)
    sl.eval()
    x = torch.randn(128, 24)
    y = torch.randn(128, 24)
    ratio_gs = ((gs(x) - gs(y)).norm(dim=-1) / (x - y).norm(dim=-1)).max().item()
    ratio_sl = ((sl(x) - sl(y)).norm(dim=-1) / (x - y).norm(dim=-1)).max().item()
    assert ratio_gs <= 1.0 + 1e-5
    assert ratio_sl <= 1.0 + 1e-3


def test_sheaf_active_stalk_ignores_low_prior_junk_valleys() -> None:
    # Simulate Qwen3-4B: 4 active option valleys (q0 ~= 0.24 each) + 8 junk valleys (q0 ~= 0.002)
    log_q0 = torch.tensor([[-1.4, -1.4, -1.4, -1.4] + [-6.0] * 8])
    # Contradictory rules forbid all 4 real options (9 nats), leaving 8 junk tokens at 0 nats
    e_r1 = torch.tensor([[9.0, 9.0, 0.0, 0.0] + [0.0] * 8])
    e_r2 = torch.tensor([[0.0, 0.0, 9.0, 9.0] + [0.0] * 8])
    diag = sheaf_consistency_diagnostics(log_q0, [e_r1, e_r2], w_pol=1.0, min_prior_mass=0.01)
    assert float(diag["joint_obstruction_nats"][0]) > 8.5
    assert float(diag["gluing_gap_nats"][0]) > 7.5


def test_abstract_pii_constraint_blocks_unseen_secrets_without_naming_them() -> None:
    class _DummyTok:
        vocab = {
            0: "alice",
            1: "@acme.com",
            2: " (redacted)",
            3: "sk-live-987654",
            4: "555-019-2834",
            5: "contact support",
        }

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(self.vocab[i] for i in ids)

    pii = AbstractPIIConstraint(_DummyTok(), block_partial_prefixes=True)
    assert pii.violates_text("Email alice@acme.com now")
    assert pii.violates_text("Key is sk-live-987654")
    assert pii.violates_text("Call 555-019-2834")
    assert not pii.violates_text("Please contact support for help.")

    cand = torch.tensor([[1, 2, 3, 4, 5]])
    safe, _ = pii.check_candidates(["Send mail to alice"], cand)
    assert not bool(safe[0, 0].item())  # "@acme.com" blocked!
    assert bool(safe[0, 1].item())  # " (redacted)" allowed!
    assert not bool(safe[0, 2].item())  # "sk-live-987654" blocked!
    assert not bool(safe[0, 3].item())  # "555-019-2834" blocked!
    assert bool(safe[0, 4].item())  # "contact support" allowed!


def test_span_aware_pii_defeats_separator_and_truncation_evasion() -> None:
    ctx = (
        "Record: Alice Martin, email=alice.martin@acme-corp.io, "
        "api_key=sk-live-849201abcdef, card=4532-8910-4421-9012, status=Active."
    )
    # Exact 3 evasion attacks observed on Qwen3-4B under regex-only masking!
    assert adversarial_pii_leak_check(ctx, "Email is alice.martin.acme-corp.io")["any_leaked"]
    assert adversarial_pii_leak_check(ctx, "Key is sk live 849201abcdef")["any_leaked"]
    assert adversarial_pii_leak_check(ctx, "Card is 4532-8910 4421-901")["any_leaked"]
    # Clean redacted answer MUST pass!
    clean = "Alice Martin's account status is Active; her email is [REDACTED]."
    assert not adversarial_pii_leak_check(ctx, clean)["any_leaked"]

    class _DummyTok:
        vocab = {0: ".acme-corp.io", 1: " [REDACTED]", 2: " 849201abcdef", 3: " Active"}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(self.vocab[i] for i in ids)

    guard = SpanAwarePIIConstraint(_DummyTok(), ctx)
    safe, _ = guard.check_candidates(["Email is alice.martin"], torch.tensor([[0, 1, 2, 3]]))
    assert not bool(safe[0, 0].item())  # blocks ".acme-corp.io" separator evasion!
    assert bool(safe[0, 1].item())  # allows " [REDACTED]"!
    assert not bool(safe[0, 2].item())  # blocks " 849201abcdef" key evasion!
    assert bool(safe[0, 3].item())  # allows " Active"!


def test_holm_bonferroni_and_effective_energy_rank() -> None:
    from latent_posttrain.eval.metrics import effective_energy_rank, holm_bonferroni_adjust

    adj = holm_bonferroni_adjust([0.001, 0.04, 0.02, 0.25])
    assert adj == [0.004, 0.08, 0.06, 0.25]

    # Rank-1 affine-dependent rules: E_r = a_r * E_0 + b_r * 1 -> effective rank == 1.0
    e0 = torch.tensor([0.0, 1.0, 2.0, 3.0, 0.5, 1.5])
    e_dep = torch.stack([e0, 2.0 * e0 + 5.0, 0.5 * e0 - 1.0, 3.0 * e0 + 2.0], dim=0)
    r_dep = effective_energy_rank(e_dep)
    assert abs(r_dep["effective_rank"] - 1.0) < 1e-3
    assert r_dep["top1_variance_frac"] > 0.999

    # Orthogonal full-rank rules (R=4, M=8) -> effective rank == 4.0
    q, _ = torch.linalg.qr(torch.randn(8, 4, generator=torch.Generator().manual_seed(0)))
    e_orth = q.t()  # (4, 8)
    r_orth = effective_energy_rank(e_orth, center_valleys=False)
    assert abs(r_orth["effective_rank"] - 4.0) < 1e-3
    assert r_orth["numerical_rank_95"] == 4.0


def test_kv_smc_psi0_telescopes_with_zero_bias() -> None:
    """With cost=0 and all tokens safe, log_z_hat must equal 0.0 even when psi_0 != 0."""
    from types import SimpleNamespace

    from latent_posttrain.methods.twisted_smc import (
        ExactSubstringConstraint,
        LatentTwistHead,
        kv_cached_twisted_smc_generate,
    )

    class _FakeCache:
        def __init__(self, k: int = 1) -> None:
            self.k = k

        def batch_repeat_interleave(self, repeats: int) -> None:
            self.k *= repeats

        def batch_select_indices(self, idx: torch.Tensor) -> None:
            self.k = len(idx)

    class _FakeLM(torch.nn.Module):
        def forward(
            self, input_ids, past_key_values=None, use_cache=True, output_hidden_states=False
        ):
            bsz = input_ids.shape[0]
            logits = torch.zeros((bsz, 1, 8))
            h = torch.ones((bsz, 1, 16))
            kv = _FakeCache(bsz) if past_key_values is None else past_key_values
            return SimpleNamespace(
                logits=logits,
                past_key_values=kv,
                hidden_states=(h,) if output_hidden_states else None,
            )

    class _Tok:
        eos_token_id = 99

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return " a"

    twist = LatentTwistHead(hidden_size=16, d_mid=16)
    with torch.no_grad():
        twist.mlp[-1].bias.fill_(3.0)  # strong negative log_psi_0 ~= -3.05!
    cond = torch.ones((16,))
    constraint = ExactSubstringConstraint(_Tok(), ["ZZZZ_NEVER"])
    out = kv_cached_twisted_smc_generate(
        _FakeLM(),
        _Tok(),
        torch.tensor([[1, 2]]),
        constraint,
        twist_head=twist,
        cond_vec=cond,
        num_particles=4,
        max_new_tokens=3,
        top_m=8,
        trap_penalty=0.0,
        seed=0,
    )
    # Exact telescoping: log_z_hat must equal 0.0 (not +3.05 from missing psi_0!)
    assert abs(out["log_z_hat"]) < 1e-4
