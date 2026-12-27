"""Diagnose geometry of CoT intermediate step states vs h0/h_pos.

Checks whether intermediate CoT step hidden states lie on the path from h0
(direct prompt) to h_pos (full CoT), which determines if process supervision
can work.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def main() -> None:
    cache = torch.load(
        "data/ebm_qwen06b_L22_multihopD4_8k_steps.pt", weights_only=False
    )
    tr = cache["train"]

    h0 = tr["h0"].float()  # (N, D)
    hp = tr["h_pos"].float()  # (N, D)
    hs = tr["h_steps"].float()  # (N, S, D)
    n, s, d = hs.shape

    print(f"N={n}, S={s} step targets, D={d}")
    print()

    # Norms.
    print("=== Norms ===")
    print(f"||h0||:       {h0.norm(dim=-1).mean():.2f}")
    print(f"||h_pos||:    {hp.norm(dim=-1).mean():.2f}")
    for k in range(s):
        print(f"||h_steps[:,{k}]||: {hs[:, k].norm(dim=-1).mean():.2f}")
    print()

    # Distances from h0.
    print("=== Distance from h0 ===")
    print(f"||h_pos - h0||:    {(hp - h0).norm(dim=-1).mean():.2f}")
    for k in range(s):
        dist = (hs[:, k] - h0).norm(dim=-1).mean()
        print(f"||h_steps[:,{k}] - h0||: {dist:.2f}")
    print()

    # Consecutive step distances.
    print("=== Consecutive step distances ===")
    for k in range(s - 1):
        dist = (hs[:, k + 1] - hs[:, k]).norm(dim=-1).mean()
        print(f"||h_steps[:,{k + 1}] - h_steps[:,{k}]||: {dist:.2f}")
    print(f"||h_pos - h_steps[:,{s - 1}]||: {(hp - hs[:, -1]).norm(dim=-1).mean():.2f}")
    print()

    # Cosine similarities with h0 and h_pos.
    print("=== Cosine similarity ===")
    cos_h0_hp = F.cosine_similarity(h0, hp, dim=-1).mean()
    print(f"cos(h0, h_pos):       {cos_h0_hp:.4f}")
    for k in range(s):
        cos_h0 = F.cosine_similarity(h0, hs[:, k], dim=-1).mean()
        cos_hp = F.cosine_similarity(hp, hs[:, k], dim=-1).mean()
        print(f"cos(h0, h_steps[:,{k}]): {cos_h0:.4f}  cos(h_pos, h_steps[:,{k}]): {cos_hp:.4f}")
    print()

    # Key question: is h_steps[:, k] on the line segment from h0 to h_pos?
    # Project h_steps[:, k] onto the h0->h_pos direction and measure perpendicular distance.
    print("=== Projection onto h0->h_pos line ===")
    direction = hp - h0  # (N, D)
    dir_norm = direction.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    dir_unit = direction / dir_norm

    total_dist = dir_norm.squeeze(-1).mean()
    print(f"Total ||h_pos - h0||: {total_dist:.2f}")

    for k in range(s):
        diff = hs[:, k] - h0  # (N, D)
        proj = (diff * dir_unit).sum(dim=-1)  # (N,) — signed projection length
        perp = (diff - proj.unsqueeze(-1) * dir_unit).norm(dim=-1)  # (N,) — perpendicular dist
        proj_frac = (proj / dir_norm.squeeze(-1)).mean()
        perp_mean = perp.mean()
        print(
            f"h_steps[:,{k}]: proj={proj.mean():.2f} ({proj_frac:.1%} of path), "
            f"perp_dist={perp_mean:.2f}"
        )

    proj_hp = ((hp - h0) * dir_unit).sum(dim=-1).mean()
    print(f"h_pos:        proj={proj_hp:.2f} (100.0% of path), perp_dist=0.00")
    print()

    # Summary: can process supervision work?
    print("=== Verdict ===")
    avg_perp = sum(
        ((hs[:, k] - h0) - (((hs[:, k] - h0) * dir_unit).sum(dim=-1, keepdim=True)) * dir_unit)
        .norm(dim=-1)
        .mean()
        for k in range(s)
    ) / s
    print(f"Average perpendicular distance of step states from h0->h_pos line: {avg_perp:.2f}")
    print(f"Total path length: {total_dist:.2f}")
    print(f"Ratio perp/total: {avg_perp / total_dist:.2%}")
    if avg_perp / total_dist > 0.3:
        print("-> Step states are FAR from the direct path. Process supervision")
        print("   forcing descent through them may conflict with CE objective.")
    else:
        print("-> Step states are close to the direct path. Process supervision")
        print("   should be compatible with CE objective.")


if __name__ == "__main__":
    main()
