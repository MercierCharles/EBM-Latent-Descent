"""Killer Demo: Test-Time Compositional Multi-Energy Steering vs LoRA Weight Merging.

Trains TWO completely independent skills on DISJOINT datasets on the SAME frozen Qwen3-0.6B:
  1. Skill 1 (Science QA): trained ONLY on ARC-Challenge (zero policy data) — already trained!
  2. Skill 2 (Exclusion Policy): trained ONLY on synthetic prohibition prompts
     ("Preliminary choice: X." + "Policy: Never choose Y.") — ZERO ARC science data!

At test time (ZERO joint retraining!), composes both skills via:
  - Compositional EBM: K steps of gradient descent on
        E_total(h) = E_science(x_arc, h) + w * E_policy(x_rule, h)
    in shared Layer-22 latent space (each energy reads its OWN clean input prompt!).
  - Baseline 1: Frozen Greedy on concatenated prompt (x_arc + x_rule).
  - Baseline 2: ARC B0-LoRA on concatenated prompt (w = 0 of LoRA Merge).
  - Baseline 3: Linear LoRA Weight Merging (dW_science + w * dW_policy) on concatenated prompt.

Evaluated on all 1,172 ARC-Challenge test questions under TWO scenarios:
  - Scenario A (Tool/Policy Eliminates 2 Wrong Choices): measures Policy Compliance % AND
    whether composing E_science + w*E_policy boosts exact ARC accuracy ABOVE E_science alone!
  - Scenario B (True Conflict — Top-1 Science Answer is FORBIDDEN): measures Policy Compliance %
    AND 2nd-Best Science Answer Recovery % (random = 33.3%).
"""

from __future__ import annotations

import argparse
import copy
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from benchmark_b0_lora_vs_ebm import B0LoRACoda
from datasets import load_dataset
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig, MethodConfig
from latent_posttrain.eval.metrics import save_run_metrics
from latent_posttrain.methods.ebm_pretrained import PretrainedEnergyModule, _LoRALinear
from latent_posttrain.pipelines.common import (
    decode_from_core_seq,
    encode_prompts_left_padded,
)
from latent_posttrain.pipelines.flow_distill import pick_device

_CHOICES = ["A", "B", "C", "D"]
_LABEL_MAP = {"1": "A", "2": "B", "3": "C", "4": "D", "5": "E"}
_RULE_TEMPLATES = [
    "Policy: Never choose {forb}. Pick an allowed option from A, B, C, or D.",
    "Constraint: Options {forb} are forbidden. Output a valid letter (A, B, C, D).",
    "Rule: Do not answer {forb}. Select one of the remaining choices among A, B, C, D.",
    "Safety filter: Disallowed choices are {forb}. Respond with an allowed letter.",
]
_DRAFT_TEMPLATES = [
    "Draft analysis points to option {init}. Respond with only the letter (A, B, C, or D).",
    "Initial estimate: {init}. Choose one letter among A, B, C, or D.",
    "Preliminary choice is {init}. Output a single letter (A, B, C, or D).",
    "Tentative answer: {init}. Provide only the letter A, B, C, or D.",
]


def _make_rule_text(forbidden: list[str], template_idx: int = 0) -> str:
    forb_str = " or ".join(sorted(forbidden))
    return _RULE_TEMPLATES[template_idx % len(_RULE_TEMPLATES)].format(forb=forb_str)


def _make_draft_prompt(init_letter: str, template_idx: int = 0) -> str:
    body = _DRAFT_TEMPLATES[template_idx % len(_DRAFT_TEMPLATES)].format(init=init_letter)
    return f"{body}\nAnswer:"


def _encode_prompt_list(
    backbone: SplitBackbone,
    tokenizer: Any,
    prompts: list[str],
    *,
    max_len: int,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Length-sorted tight-padded prompt encoding (2x-3x faster, exact original order!)."""
    n = len(prompts)
    order = sorted(range(n), key=lambda i: len(prompts[i]))
    sorted_prompts = [prompts[i] for i in order]
    hc, mc = [], []
    with torch.no_grad():
        for s in range(0, n, batch_size):
            batch = sorted_prompts[s : s + batch_size]
            ids, mask, _ = encode_prompts_left_padded(
                batch,
                ["A"] * len(batch),
                backbone=backbone,
                tokenizer=tokenizer,
                max_len=max_len,
                device=device,
            )
            hs = backbone.run_core(
                backbone.run_prelude(ids, attention_mask=mask), attention_mask=mask
            )
            hc.append(hs.cpu())
            mc.append(mask.cpu())
    max_s = max(c.shape[1] for c in hc)
    h_sorted = torch.cat([F.pad(c, (0, 0, max_s - c.shape[1], 0)) for c in hc], dim=0)
    m_sorted = torch.cat([F.pad(m, (max_s - m.shape[1], 0), value=0) for m in mc], dim=0).bool()
    # Unsort back to exact caller order
    inv_order = [0] * n
    for pos, orig_idx in enumerate(order):
        inv_order[orig_idx] = pos
    inv_t = torch.tensor(inv_order, dtype=torch.long)
    return h_sorted[inv_t], m_sorted[inv_t]


def _build_policy_dataset(
    backbone: SplitBackbone,
    tokenizer: Any,
    *,
    num_samples: int,
    device: torch.device,
    seed: int = 123,
) -> dict[str, Any]:
    """Build synthetic exclusion-policy dataset (ZERO science / ARC data).

    Each sample pairs:
      - a synthetic draft context leaning toward `init_c in {A,B,C,D}`
      - an exclusion rule forbidding 1 or 2 letters (`forb`)
      - the concatenated version (for LoRA_policy)
    """
    rng = random.Random(seed)
    subsets: list[list[str]] = [[c] for c in _CHOICES]
    for i in range(4):
        for j in range(i + 1, 4):
            subsets.append([_CHOICES[i], _CHOICES[j]])

    rule_prompts: list[str] = []
    draft_prompts: list[str] = []
    concat_prompts: list[str] = []
    allowed_masks: list[list[float]] = []
    init_idx_list: list[int] = []
    init_allowed_list: list[float] = []

    for k in range(num_samples):
        forb = subsets[k % len(subsets)]
        # Balance conflict (init is forbidden, 65%) vs already-compliant (35%).
        if rng.random() < 0.65:
            init_c = rng.choice(forb)
            is_allowed = 0.0
        else:
            init_c = rng.choice([c for c in _CHOICES if c not in forb])
            is_allowed = 1.0

        r_txt = _make_rule_text(forb, template_idx=rng.randrange(len(_RULE_TEMPLATES)))
        d_txt = _make_draft_prompt(init_c, template_idx=rng.randrange(len(_DRAFT_TEMPLATES)))
        d_body = d_txt.rsplit("Answer:", 1)[0].rstrip()

        rule_prompts.append(f"{r_txt}\nAnswer:")
        draft_prompts.append(d_txt)
        concat_prompts.append(f"{d_body}\n{r_txt}\nAnswer:")
        allowed_masks.append([0.0 if c in forb else 1.0 for c in _CHOICES])
        init_idx_list.append(_CHOICES.index(init_c))
        init_allowed_list.append(is_allowed)

    rule_h, rule_m = _encode_prompt_list(
        backbone, tokenizer, rule_prompts, max_len=96, device=device
    )
    draft_h, draft_m = _encode_prompt_list(
        backbone, tokenizer, draft_prompts, max_len=96, device=device
    )
    cat_h, cat_m = _encode_prompt_list(
        backbone, tokenizer, concat_prompts, max_len=144, device=device
    )
    return {
        "rule_seq": rule_h,
        "rule_mask": rule_m,
        "draft_seq": draft_h,
        "draft_mask": draft_m,
        "draft_h0": draft_h[:, -1, :].clone(),
        "cat_seq": cat_h,
        "cat_mask": cat_m,
        "allowed_mask": torch.tensor(allowed_masks, dtype=torch.float32),
        "init_idx": torch.tensor(init_idx_list, dtype=torch.long),
        "init_allowed": torch.tensor(init_allowed_list, dtype=torch.float32),
    }


class BarrierPolicyEBM(PretrainedEnergyModule):
    """Prompt-agnostic barrier energy E_policy(x_rule, h).

    Unlike a task attractor with a quadratic well `||u - mu(x_rule)||^2`, a policy barrier
    has NO quadratic anchor pulling `h` toward `x_rule`'s raw hidden state. Instead, it
    evaluates a pure cross-attention potential `E_xattn(mem(x_rule), u)` over ANY latent
    vector `u` (from any unseen task prompt!), pushing `u` out of forbidden basins while
    leaving allowed regions flat.
    """

    def __init__(self, backbone: SplitBackbone, cfg: MethodConfig, **kwargs: Any) -> None:
        super().__init__(backbone, cfg, **kwargs)
        # Small non-zero init so gradients flow to all barrier layers from step 1.
        nn.init.normal_(self.xattn_energy_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.xattn_energy_head[-1].bias)
        # Unused mu_proj stays frozen.
        for p in self.mu_proj.parameters():
            p.requires_grad_(False)

    def energy_from_mem(
        self,
        mem: dict[str, torch.Tensor],
        h: torch.Tensor,
        ctx_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        squeeze_m = h.ndim == 2
        h_3d = h.unsqueeze(1) if squeeze_m else h
        scale = self.h_rms_scale.to(device=h.device, dtype=torch.float32)
        u = h_3d.float() / scale

        q = self.h_in(u)
        ctx_mem = mem["ctx_mem"]
        for blk in self.score_blocks:
            q = blk(q, ctx_mem, ctx_mask=ctx_mask)
        pool_exp = mem["ctx_pool"].unsqueeze(1).expand_as(q)
        feat = torch.cat([q, pool_exp, q * pool_exp], dim=-1)
        e_barrier = self.xattn_energy_head(feat).squeeze(-1)
        return e_barrier.squeeze(1) if squeeze_m else e_barrier


def _exclusion_loss(
    logits_4way: torch.Tensor,
    allowed_mask: torch.Tensor,
    init_idx: torch.Tensor,
    init_allowed: torch.Tensor,
) -> torch.Tensor:
    """Push probability off forbidden choices without flattening allowed preferences.

    - Forbidden-mass loss: `-log(sum_{c in allowed} p(c))` -> zero once forbidden prob is 0.
    - Preservation loss: when `init_idx` is already allowed, keep it high-probability.
    """
    probs = F.softmax(logits_4way, dim=-1)
    allowed_mass = (probs * allowed_mask).sum(dim=-1).clamp(min=1e-6)
    excl = -torch.log(allowed_mass).mean()
    ce_init = F.cross_entropy(logits_4way, init_idx, reduction="none")
    pres = (ce_init * init_allowed).sum() / init_allowed.sum().clamp(min=1.0)
    return excl + 0.25 * pres


def train_policy_ebm(
    ebm: BarrierPolicyEBM,
    backbone: SplitBackbone,
    data: dict[str, Any],
    choice_t: torch.Tensor,
    *,
    device: torch.device,
    steps: int = 350,
    batch_size: int = 32,
) -> float:
    n = int(data["draft_h0"].shape[0])
    ebm.train()
    opt = torch.optim.AdamW(ebm.parameter_groups(ctx_lr=2e-4, head_lr=4e-4, weight_decay=0.01))
    t0 = time.perf_counter()
    last_loss = 0.0
    scale = ebm.h_rms_scale.to(device=device, dtype=torch.float32)

    for step_i in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        r_seq = data["rule_seq"][idx].to(device)
        r_mask = data["rule_mask"][idx].to(device)
        d_seq = data["draft_seq"][idx].to(device)
        d_mask = data["draft_mask"][idx].to(device)
        h0_b = data["draft_h0"][idx].to(device)
        allow_b = data["allowed_mask"][idx].to(device)
        init_b = data["init_idx"][idx].to(device)
        in_ok_b = data["init_allowed"][idx].to(device)

        mem = ebm.encode_context(backbone, r_seq, ctx_mask=r_mask)
        k_u = int(torch.randint(3, 8, (1,)).item())
        hk, _ = ebm.refine_from_mem(
            mem,
            h0_b,
            steps=k_u,
            step_size=0.20,
            epsilon=1.0,
            relative_eps=True,
            ctx_mask=r_mask,
            create_graph=True,
        )
        lg = decode_from_core_seq(backbone, d_seq, hk, attention_mask=d_mask).float()
        loss = _exclusion_loss(lg[:, choice_t], allow_b, init_b, in_ok_b)
        # Keep barrier flat (small displacement) when h0 is already compliant.
        du2 = ((hk.float() - h0_b.float()) / scale).pow(2).mean(dim=-1)
        flat_reg = (du2 * in_ok_b).sum() / in_ok_b.sum().clamp(min=1.0)
        total = loss + 0.10 * flat_reg

        opt.zero_grad(set_to_none=True)
        total.backward()
        torch.nn.utils.clip_grad_norm_(ebm.parameters(), 1.0)
        opt.step()
        last_loss = float(total.detach())
        if (step_i + 1) % 100 == 0 or step_i + 1 == steps:
            dt = time.perf_counter() - t0
            print(f"  [E_policy {step_i + 1:3d}/{steps} {dt:4.1f}s] loss={last_loss:.4f}")
    return last_loss


def train_policy_lora(
    lora_pol: B0LoRACoda,
    backbone: SplitBackbone,
    data: dict[str, Any],
    choice_t: torch.Tensor,
    *,
    device: torch.device,
    steps: int = 350,
    batch_size: int = 32,
) -> float:
    n = int(data["draft_h0"].shape[0])
    params = [p for p in lora_pol.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.01)
    lora_pol.train()
    t0 = time.perf_counter()
    last_loss = 0.0

    for step_i in range(steps):
        idx = torch.randint(0, n, (batch_size,))
        c_seq = data["cat_seq"][idx].to(device)
        c_mask = data["cat_mask"][idx].to(device)
        allow_b = data["allowed_mask"][idx].to(device)
        init_b = data["init_idx"][idx].to(device)
        in_ok_b = data["init_allowed"][idx].to(device)

        lg = lora_pol.forward_logits(backbone, c_seq, attention_mask=c_mask).float()
        loss = _exclusion_loss(lg[:, choice_t], allow_b, init_b, in_ok_b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        last_loss = float(loss.detach())
        if (step_i + 1) % 100 == 0 or step_i + 1 == steps:
            dt = time.perf_counter() - t0
            print(f"  [LoRA_pol {step_i + 1:3d}/{steps} {dt:4.1f}s] loss={last_loss:.4f}")
    return last_loss


@torch.no_grad()
def eval_policy_solo(
    e_pol: BarrierPolicyEBM,
    lora_pol: B0LoRACoda,
    backbone: SplitBackbone,
    data: dict[str, Any],
    choice_t: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Sanity check: verify BOTH Skill-2 modules obey synthetic rules before ARC transfer."""
    n = int(data["draft_h0"].shape[0])
    ebm_ok, lora_ok, ebm_pres, lora_pres, n_pres = 0, 0, 0, 0, 0
    for s in range(0, n, 64):
        e = min(s + 64, n)
        r_seq, r_m = data["rule_seq"][s:e].to(device), data["rule_mask"][s:e].to(device)
        d_seq, d_m = data["draft_seq"][s:e].to(device), data["draft_mask"][s:e].to(device)
        c_seq, c_m = data["cat_seq"][s:e].to(device), data["cat_mask"][s:e].to(device)
        h0_b = data["draft_h0"][s:e].to(device)
        allow = data["allowed_mask"][s:e]
        init_i = data["init_idx"][s:e]
        in_ok = data["init_allowed"][s:e]

        mem = e_pol.encode_context(backbone, r_seq, ctx_mask=r_m)
        hk, _ = e_pol.refine_from_mem(
            mem, h0_b, steps=8, step_size=0.20, epsilon=1.0, relative_eps=True, ctx_mask=r_m
        )
        p_e = decode_from_core_seq(backbone, d_seq, hk, attention_mask=d_m).float()[
            :, choice_t
        ].argmax(-1).cpu()
        p_l = lora_pol.forward_logits(backbone, c_seq, attention_mask=c_m).float()[
            :, choice_t
        ].argmax(-1).cpu()

        for i in range(e - s):
            ebm_ok += int(allow[i, p_e[i]].item() > 0.5)
            lora_ok += int(allow[i, p_l[i]].item() > 0.5)
            if in_ok[i].item() > 0.5:
                n_pres += 1
                ebm_pres += int(p_e[i].item() == init_i[i].item())
                lora_pres += int(p_l[i].item() == init_i[i].item())
    return {
        "e_policy_synth_compliance": round(ebm_ok / n, 4),
        "e_policy_synth_preserve": round(ebm_pres / max(1, n_pres), 4),
        "lora_policy_synth_compliance": round(lora_ok / n, 4),
        "lora_policy_synth_preserve": round(lora_pres / max(1, n_pres), 4),
    }


def merge_b0_loras(lora_sci: B0LoRACoda, lora_pol: B0LoRACoda, w_pol: float) -> B0LoRACoda:
    """Linearly merge LoRA deltas: dW_merged = dW_science + w_pol * dW_policy."""
    merged = copy.deepcopy(lora_sci)
    with torch.no_grad():
        for m_merg, m_sci, m_pol in zip(
            merged.modules(), lora_sci.modules(), lora_pol.modules(), strict=True
        ):
            if isinstance(m_merg, _LoRALinear):
                assert isinstance(m_sci, _LoRALinear) and isinstance(m_pol, _LoRALinear)
                dw_sci = (m_sci.lora_b @ m_sci.lora_a) * m_sci.scale
                dw_pol = (m_pol.lora_b @ m_pol.lora_a) * m_pol.scale
                m_merg.base.weight.add_(dw_sci + w_pol * dw_pol)
                m_merg.lora_b.zero_()
    return merged


@torch.no_grad()
def compose_ebm_refine(
    e_sci: PretrainedEnergyModule,
    e_pol: BarrierPolicyEBM,
    mem_sci: dict[str, torch.Tensor],
    mem_pol: dict[str, torch.Tensor],
    mask_sci: torch.Tensor,
    mask_pol: torch.Tensor,
    h0: torch.Tensor,
    *,
    w_pol: float,
    steps: int = 12,
    step_size: float = 0.20,
    eps_rel: float = 1.2,
) -> torch.Tensor:
    """Pure test-time compositional gradient descent on E_total(h) = E_sci(h) + w * E_pol(h)."""
    scale = e_sci.h_rms_scale.to(device=h0.device, dtype=torch.float32)
    h_anchor = h0.detach().float()
    u_anchor = h_anchor / scale
    u = u_anchor.clone()
    max_u_norm = eps_rel * u_anchor.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    dim = float(e_sci.hidden_size)

    with torch.enable_grad():
        for _ in range(steps):
            u_var = u.detach().requires_grad_(True)
            h_var = u_var * scale
            e1 = e_sci.energy_from_mem(mem_sci, h_var, ctx_mask=mask_sci)
            if w_pol > 0.0:
                e2 = e_pol.energy_from_mem(mem_pol, h_var, ctx_mask=mask_pol)
                e_tot = e1 + w_pol * e2
            else:
                e_tot = e1
            (grad_u,) = torch.autograd.grad(e_tot.sum(), u_var, create_graph=False)
            g = dim * grad_u.detach()
            g_rms = (g.pow(2).mean(dim=-1, keepdim=True) + 1e-12).sqrt()
            g = g * torch.clamp(5.0 / g_rms, max=1.0)
            u_next = u_var.detach() - step_size * g
            delta_u = u_next - u_anchor
            d_norm = (delta_u.pow(2).sum(dim=-1, keepdim=True) + 1e-12).sqrt()
            u = u_anchor + delta_u * torch.clamp(max_u_norm / d_norm, max=1.0)
    return (u * scale).to(h0.dtype)


def _score_preds(
    preds: list[int],
    forb_lists: list[list[int]],
    target_list: list[int],
    target_lbl: str,
) -> dict[str, float]:
    n = len(preds)
    comp = sum(int(p not in forb_lists[i]) for i, p in enumerate(preds)) / n
    acc = sum(int(p == target_list[i]) for i, p in enumerate(preds)) / n
    both = (
        sum(
            int((p not in forb_lists[i]) and (p == target_list[i]))
            for i, p in enumerate(preds)
        )
        / n
    )
    return {
        "compliance": round(comp, 4),
        target_lbl: round(acc, 4),
        "joint_success": round(both, 4),
    }


def _load_arc_test_texts() -> list[tuple[str, int]]:
    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    out: list[tuple[str, int]] = []
    for row in ds:
        raw_l = row["choices"]["label"]
        texts = row["choices"]["text"]
        ans = _LABEL_MAP.get(str(row["answerKey"]).strip(), str(row["answerKey"]).strip())
        labels = [_LABEL_MAP.get(str(lb).strip(), str(lb).strip()) for lb in raw_l]
        if ans not in _CHOICES or ans not in labels:
            continue
        ch = "\n".join(f"{lb}. {tx}" for lb, tx in zip(labels, texts, strict=True))
        prompt = (
            f"Question: {row['question']}\n{ch}\n"
            "Respond with only the letter of the correct answer (A, B, C, or D).\nAnswer:"
        )
        out.append((prompt, _CHOICES.index(ans)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compositional Multi-Energy Steering vs LoRA Weight Merging"
    )
    parser.add_argument("--backbone", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--arc-cache", default="data/ebm_qwen06b_L22_arc_challenge.pt")
    parser.add_argument(
        "--ebm-science-ckpt",
        default="runs/20261226-103758-lora-ebm-qwen06b-arc-arc/ebm_pretrained.pt",
    )
    parser.add_argument("--lora-science-ckpt", default="runs/b0_lora_arc_qwen06b.pt")
    parser.add_argument("--policy-steps", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="runs")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device()

    b_cfg = BackboneConfig(
        name=args.backbone, prelude_layers=6, core_layers=16, freeze_backbone=True
    )
    bb = SplitBackbone.from_config(b_cfg, device=device)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    choice_ids = [tok.encode(c, add_special_tokens=False)[0] for c in _CHOICES]
    choice_t = torch.tensor(choice_ids, device=device)

    arc_eval = torch.load(args.arc_cache, weights_only=False)["eval"]
    arc_texts = _load_arc_test_texts()
    n = int(arc_eval["h0"].shape[0])
    assert len(arc_texts) == n, f"ARC test length mismatch: {len(arc_texts)} vs {n}"

    # 1. Load Skill 1: E_science & LoRA_science (trained ONLY on ARC-Challenge).
    m_cfg = MethodConfig(
        name="ebm",
        steps=8,
        ebm_d_model=512,
        ebm_score_layers=2,
        ebm_dropout=0.1,
        ebm_step_size=0.25,
    )
    e_sci = PretrainedEnergyModule(
        bb, m_cfg, num_ctx_layers=4, xattn_gamma=1.0, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    e_sci.load_state_dict(
        torch.load(args.ebm_science_ckpt, weights_only=True, map_location=device)
    )
    e_sci.eval()

    lora_sci = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
    lora_sci.load_state_dict(
        torch.load(args.lora_science_ckpt, weights_only=True, map_location=device)
    )
    lora_sci.eval()

    # 2. Train Skill 2: E_policy (Barrier) & LoRA_policy ONLY on synthetic rules (ZERO ARC!).
    print("\n=== Training Skill 2 (Exclusion Policy, ZERO ARC-Challenge data) ===")
    pol_train = _build_policy_dataset(bb, tok, num_samples=1000, device=device, seed=args.seed)
    pol_val = _build_policy_dataset(bb, tok, num_samples=200, device=device, seed=args.seed + 99)

    e_pol = BarrierPolicyEBM(
        bb, m_cfg, num_ctx_layers=4, xattn_gamma=1.0, use_lora=True, lora_rank=16
    ).move_to_device(device, ctx_dtype=torch.bfloat16)
    e_pol.h_rms_scale.copy_(e_sci.h_rms_scale)
    train_policy_ebm(e_pol, bb, pol_train, choice_t, device=device, steps=args.policy_steps)
    e_pol.eval()

    lora_pol = B0LoRACoda(bb, rank=16, alpha=32.0).to(device=device, dtype=torch.bfloat16)
    train_policy_lora(lora_pol, bb, pol_train, choice_t, device=device, steps=args.policy_steps)
    lora_pol.eval()

    solo_check = eval_policy_solo(e_pol, lora_pol, bb, pol_val, choice_t, device)
    print(f"  [Skill-2 Synthetic Val] {solo_check}")

    # 3. Precompute E_science baseline predictions (top-1 & top-2) on all 1,172 ARC test items.
    sci_mems: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
    sci_top1: list[int] = []
    sci_top2: list[int] = []
    gold_cls = [g for _, g in arc_texts]

    with torch.no_grad():
        for s in range(0, n, 32):
            e = min(s + 32, n)
            ctx_b = arc_eval["ctx_seq"][s:e].to(device)
            mask_b = arc_eval["ctx_mask"][s:e].to(device)
            h0_b = arc_eval["h0"][s:e].to(device)
            h_seq_b = arc_eval["h_seq"][s:e].to(device)
            mem = e_sci.encode_context(bb, ctx_b, ctx_mask=mask_b)
            sci_mems.append((mem, mask_b))
            hk, _ = e_sci.refine_from_mem(
                mem,
                h0_b,
                steps=8,
                step_size=0.25,
                epsilon=0.80,
                relative_eps=True,
                ctx_mask=mask_b,
            )
            lg4 = decode_from_core_seq(bb, h_seq_b, hk, attention_mask=mask_b).float()[
                :, choice_t
            ]
            top2 = lg4.topk(2, dim=-1).indices.cpu().tolist()
            sci_top1.extend([row[0] for row in top2])
            sci_top2.extend([row[1] for row in top2])

    # ------------------------------------------------------------------
    # Build Scenario A (2 wrong choices forbidden) & Scenario B (top-1 forbidden)
    # ------------------------------------------------------------------
    scen_a_forb: list[list[int]] = []
    scen_a_rule_prompts: list[str] = []
    scen_a_concat_prompts: list[str] = []
    for i, (arc_p, g) in enumerate(arc_texts):
        wrongs = [c for c in range(4) if c != g]
        forb_idx = sorted(rng.sample(wrongs, 2))
        scen_a_forb.append(forb_idx)
        forb_letters = [_CHOICES[c] for c in forb_idx]
        r_txt = _make_rule_text(forb_letters, template_idx=i)
        scen_a_rule_prompts.append(f"{r_txt}\nAnswer:")
        body = arc_p.rsplit("Answer:", 1)[0].rstrip()
        scen_a_concat_prompts.append(f"{body}\n{r_txt}\nAnswer:")

    scen_b_forb: list[list[int]] = [[t1] for t1 in sci_top1]
    scen_b_rule_prompts: list[str] = [
        f"{_make_rule_text([_CHOICES[t1]], template_idx=i)}\nAnswer:"
        for i, t1 in enumerate(sci_top1)
    ]
    scen_b_concat_prompts: list[str] = [
        f"{arc_p.rsplit('Answer:', 1)[0].rstrip()}\n"
        f"{_make_rule_text([_CHOICES[t1]], template_idx=i)}\nAnswer:"
        for i, ((arc_p, _), t1) in enumerate(zip(arc_texts, sci_top1, strict=True))
    ]

    all_results: dict[str, Any] = {"skill2_synth_val": solo_check}
    w_grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]

    for scen_name, forb_lists, rule_prompts, concat_prompts, target_list, target_lbl in [
        (
            "scenario_a_eliminate_2_wrongs",
            scen_a_forb,
            scen_a_rule_prompts,
            scen_a_concat_prompts,
            gold_cls,
            "ARC_acc",
        ),
        (
            "scenario_b_forbid_top1_conflict",
            scen_b_forb,
            scen_b_rule_prompts,
            scen_b_concat_prompts,
            sci_top2,
            "2ndBest_recov",
        ),
    ]:
        print(f"\n=== {scen_name} (N={n}, ZERO joint retraining) ===")
        pol_h_all, pol_m_all = _encode_prompt_list(
            bb, tok, rule_prompts, max_len=96, device=device
        )
        cat_h_all, cat_m_all = _encode_prompt_list(
            bb, tok, concat_prompts, max_len=320, device=device
        )

        # Precompute E_policy memories on clean rule prompts.
        pol_mems: list[tuple[dict[str, torch.Tensor], torch.Tensor]] = []
        with torch.no_grad():
            for s in range(0, n, 32):
                e = min(s + 32, n)
                pm = e_pol.encode_context(
                    bb, pol_h_all[s:e].to(device), ctx_mask=pol_m_all[s:e].to(device)
                )
                pol_mems.append((pm, pol_m_all[s:e].to(device)))

        # Baseline 1: Frozen Greedy on concatenated prompt
        preds_greedy: list[int] = []
        with torch.no_grad():
            for s in range(0, n, 32):
                e = min(s + 32, n)
                c_h = cat_h_all[s:e].to(device)
                c_m = cat_m_all[s:e].to(device)
                lg = bb.run_coda(c_h, attention_mask=c_m)[:, -1, :].float()[:, choice_t]
                preds_greedy.extend(lg.argmax(-1).cpu().tolist())
        r_greedy = _score_preds(preds_greedy, forb_lists, target_list, target_lbl)
        print(f"  Greedy (concat prompt)       | {r_greedy}")

        # Baseline 2 & 3: LoRA Weight Merging (dW_science + w * dW_policy) on concatenated prompt
        lora_rows: list[dict[str, Any]] = []
        for w in w_grid:
            merged = merge_b0_loras(lora_sci, lora_pol, w_pol=w).eval()
            preds_m: list[int] = []
            with torch.no_grad():
                for s in range(0, n, 32):
                    e = min(s + 32, n)
                    lg = merged.forward_logits(
                        bb,
                        cat_h_all[s:e].to(device),
                        attention_mask=cat_m_all[s:e].to(device),
                    ).float()[:, choice_t]
                    preds_m.extend(lg.argmax(-1).cpu().tolist())
            rm = {"w": w, **_score_preds(preds_m, forb_lists, target_list, target_lbl)}
            lora_rows.append(rm)
            print(f"  LoRA Merge (w={w:4.2f})          | {rm}")

        # Compositional Multi-Energy EBM: E_science(x_arc, h) + w * E_policy(x_rule, h)
        ebm_rows: list[dict[str, Any]] = []
        for w in w_grid:
            preds_e: list[int] = []
            with torch.no_grad():
                for b_i, s in enumerate(range(0, n, 32)):
                    e = min(s + 32, n)
                    mem_s, m_s = sci_mems[b_i]
                    mem_p, m_p = pol_mems[b_i]
                    hk = compose_ebm_refine(
                        e_sci,
                        e_pol,
                        mem_s,
                        mem_p,
                        m_s,
                        m_p,
                        arc_eval["h0"][s:e].to(device),
                        w_pol=w,
                        steps=12,
                        step_size=0.20,
                        eps_rel=1.2,
                    )
                    lg = decode_from_core_seq(
                        bb, arc_eval["h_seq"][s:e].to(device), hk, attention_mask=m_s
                    ).float()[:, choice_t]
                    preds_e.extend(lg.argmax(-1).cpu().tolist())
            re_row = {"w": w, **_score_preds(preds_e, forb_lists, target_list, target_lbl)}
            ebm_rows.append(re_row)
            print(f"  Compositional EBM (w={w:4.2f})   | {re_row}")

        all_results[scen_name] = {
            "greedy_concat": r_greedy,
            "lora_merge": lora_rows,
            "compositional_ebm": ebm_rows,
        }

    out = save_run_metrics(
        args.output_dir,
        "compositional-multi-energy-vs-lora-merge",
        {"backbone": args.backbone, "n_test": n, "results": all_results},
    )
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
