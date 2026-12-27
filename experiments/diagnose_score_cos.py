"""Diagnose why score_cos plateaus at ~0.5.

Loads a trained EBM checkpoint and measures:
1. score_cos at different points along the h0->h_pos path
2. Energy landscape smoothness (finite differences)
3. Whether the energy gradient direction is consistent
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F

from latent_posttrain.config import MethodConfig
from latent_posttrain.methods.ebm import EnergyBasedLatentModule
from latent_posttrain.pipelines.ebm_descent import _extract_ctx_inputs
from latent_posttrain.pipelines.flow_distill import pick_device


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="data/ebm_qwen06b_L22_multihopD4_8k.pt")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ebm-d-model", type=int, default=512)
    parser.add_argument("--ebm-ctx-layers", type=int, default=2)
    parser.add_argument("--ebm-score-layers", type=int, default=2)
    parser.add_argument("--n-samples", type=int, default=64)
    args = parser.parse_args()

    device = pick_device()
    cached = torch.load(args.cache, weights_only=False)
    eval_data = cached["eval"]

    m_cfg = MethodConfig(name="ebm", steps=10)
    m_cfg.ebm_d_model = args.ebm_d_model
    m_cfg.ebm_ctx_layers = args.ebm_ctx_layers
    m_cfg.ebm_score_layers = args.ebm_score_layers

    # Load checkpoint to infer hidden size.
    sd = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    hidden_size = sd["h_in"].weight.shape[1]
    ebm = EnergyBasedLatentModule(hidden_size, m_cfg).to(device=device, dtype=torch.float32)
    ebm.load_state_dict(sd)
    ebm.eval()
    ebm.set_latent_scale(eval_data["h0"])

    n = min(args.n_samples, int(eval_data["h0"].shape[0]))
    idx = torch.arange(n)
    ctx_b, mask_b = _extract_ctx_inputs(eval_data, idx, ctx_mode="core", device=device)
    h0_b = eval_data["h0"][:n].to(device).float()
    hp_b = eval_data["h_pos"][:n].to(device).float()

    ctx_mem, ctx_pool = ebm.encode_context(ctx_b, ctx_mask=mask_b)
    scale = ebm.h_rms_scale.to(device)

    print(f"N={n}, hidden_size={hidden_size}, scale={float(scale):.4f}")
    print()

    # 1. score_cos along the h0->h_pos path at different t values.
    print("=== score_cos along h0->h_pos path ===")
    direction = (hp_b - h0_b) / scale  # in u-space
    dir_norm = direction.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    dir_unit = direction / dir_norm

    for t in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        u_t = (h0_b + t * (hp_b - h0_b)) / scale
        u_t = u_t.detach().requires_grad_(True)
        e = ebm.energy_from_mem(ctx_mem, ctx_pool, u_t * scale, ctx_mask=mask_b)
        (grad_u,) = torch.autograd.grad(e.sum(), u_t)
        score = -float(hidden_size) * grad_u
        # Target direction: towards h_pos.
        target = dir_unit.squeeze(-1)
        cos = F.cosine_similarity(score, target, dim=-1).mean()
        grad_rms = score.pow(2).mean(dim=-1).sqrt().mean()
        print(f"  t={t:.1f}: score_cos={float(cos):.4f}  grad_rms={float(grad_rms):.4f}")

    # 2. Energy values along the path.
    print()
    print("=== Energy along h0->h_pos path ===")
    for t in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        u_t = (h0_b + t * (hp_b - h0_b)) / scale
        e = ebm.energy_from_mem(ctx_mem, ctx_pool, u_t, ctx_mask=mask_b)
        print(f"  t={t:.1f}: E={float(e.mean()):.4f}  std={float(e.std()):.4f}")

    # 3. Energy at h0, h_pos, h_neg, and random points.
    print()
    print("=== Energy at key points ===")
    hn_b = eval_data["h_neg"][:n].to(device).float()
    for name, h in [("h0", h0_b), ("h_pos", hp_b), ("h_neg", hn_b)]:
        e = ebm.energy_from_mem(ctx_mem, ctx_pool, h, ctx_mask=mask_b)
        print(f"  E({name}): {float(e.mean()):.4f}  std={float(e.std()):.4f}")

    # Random points at various radii from h0.
    h0_norm = h0_b.norm(dim=-1, keepdim=True)
    for radius in [0.1, 0.3, 0.5, 0.8, 1.2]:
        noise = torch.randn_like(h0_b)
        noise = noise / noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        h_rand = h0_b + noise * radius * h0_norm
        e = ebm.energy_from_mem(ctx_mem, ctx_pool, h_rand, ctx_mask=mask_b)
        print(
            f"  E(h0 + {radius:.1f}*||h0||*noise): {float(e.mean()):.4f}  std={float(e.std()):.4f}"
        )

    # 4. Gradient consistency: does -grad point towards lower energy?
    print()
    print("=== Gradient descent consistency ===")
    u = (h0_b / scale).detach().requires_grad_(True)
    e0 = ebm.energy_from_mem(ctx_mem, ctx_pool, u * scale, ctx_mask=mask_b)
    (g0,) = torch.autograd.grad(e0.sum(), u)
    # Take a small step in -grad direction.
    for lr in [0.01, 0.05, 0.1, 0.2]:
        u_next = (u - lr * float(hidden_size) * g0).detach()
        e1 = ebm.energy_from_mem(ctx_mem, ctx_pool, u_next * scale, ctx_mask=mask_b)
        delta_e = float((e1 - e0).mean())
        print(f"  lr={lr:.2f}: ΔE={delta_e:.6f} ({'↓' if delta_e < 0 else '↑'})")


if __name__ == "__main__":
    main()
