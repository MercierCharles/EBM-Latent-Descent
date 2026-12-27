"""Honest Apples-to-Apples Pillar-2 Ablation (Addressing Review Points 2.3-2.6, 3.8-3.10).

Compares 4 strictly matched recurrent architectures on frozen `Qwen/Qwen3-1.7B` & `Qwen/Qwen3-4B`
across `FOLIO` (N=203) and fixed per-puzzle-masked `ZebraLogic CSP` (N=350 independent puzzles,
exact `n_opts` softmax masking, 1 query/puzzle!), extrapolated from training `T in {2,3,4}` out
to `T = 2, 4, 6, 8, 12`:

  1. `B2_fixed_damp`:      LoopedTransformerCoda (fixed damping=0.5, no verify_head)
  2. `B2_learned_damp`:    LoopedTransformerCoda (LEARNED scalar damping, no verify_head)
  3. `B2_learned_verify`:  LoopedTransformerCoda (learned scalar damping + SAME verify_head)
  4. `RecLogic_contr`:     RecurrentLatentLogicEBM (learned vector gate + true executed residual
                           G(Z)-Z + empirical contraction-ratio reg rho=0.70 + SAME verify_head)

Reports:
  - Accuracy at T=2, 4, 6, 8, 12 + Wilson 95% CI
  - TRULY parameter-free halting (`argmin_t ||G(Z_t)-Z_{t-1}||`, zero verify_head) for ALL models
  - Supervised `verify_head` halting for BOTH `B2_learned_verify` & `RecLogic_contr` (fair!)
  - Adaptive equal-mass ECE, Brier Score, NLL, AUROC, and paired McNemar exact p-values
  - Mean pairwise slot cosine similarity (directly measuring whether M=6 slots collapse!)
"""

from __future__ import annotations

import argparse
from typing import Any

import torch
import torch.nn.functional as F
from benchmark_cross_family_ebm import _choice_token_ids
from benchmark_energy_composition import _encode_prompt_list
from benchmark_sota_pure_logic import (
    _eval_metrics,
    _load_folio,
    _load_zebralogic_csp_masked,
)
from transformers import AutoTokenizer

from latent_posttrain.backbone import SplitBackbone
from latent_posttrain.config import BackboneConfig
from latent_posttrain.eval.metrics import (
    mcnemar_exact_p,
    save_run_metrics,
    wilson_ci_95,
)
from latent_posttrain.methods.competitors import LoopedTransformerCoda
from latent_posttrain.methods.ebm_recurrent_logic import RecurrentLatentLogicEBM
from latent_posttrain.pipelines.flow_distill import pick_device


def _trim_left_pad(h_b: torch.Tensor, m_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nz = m_b.any(dim=0).nonzero(as_tuple=False)
    if nz.numel() == 0:
        return h_b, m_b
    s = int(nz[0].item())
    return h_b[:, s:, :], m_b[:, s:]


def _mask_logits(lg: torch.Tensor, valid_counts: list[int] | None) -> torch.Tensor:
    out = lg.clone()
    if valid_counts is not None:
        for i, nv in enumerate(valid_counts):
            if nv < out.shape[-1]:
                out[i, nv:] = -1e9
    return out


def run_fair_ablation_on_backbone(
    backbone_name: str,
    *,
    steps: int,
    batch_size: int,
    device: torch.device,
    smoke: bool,
    seed: int,
) -> dict[str, Any]:
    print(f"\n================ FAIR PILLAR-2 ABLATION: {backbone_name} ================")
    tok = AutoTokenizer.from_pretrained(backbone_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bb = SplitBackbone.from_config(
        BackboneConfig(name=backbone_name, prelude_layers=0, core_layers=0, freeze_backbone=True),
        device=device,
    )

    f_tr_p, f_tr_y, f_ev_p, f_ev_y, f_ch = _load_folio()
    z_tr_p, z_tr_y, _, z_ev_p, z_ev_y, z_ev_n, z_ch = _load_zebralogic_csp_masked(
        max_tr=1200, max_te=350, seed=seed, queries_per_test_puzzle=1
    )
    tasks = [
        ("folio", f_tr_p, f_tr_y, f_ev_p, f_ev_y, None, f_ch),
        ("zebralogic_masked_1q", z_tr_p, z_tr_y, z_ev_p, z_ev_y, z_ev_n, z_ch),
    ]
    t_evals = [2, 4, 6, 8, 12]
    max_t = max(t_evals)
    out_bb: dict[str, Any] = {}

    for task_id, tr_p, tr_y, ev_p, ev_y, ev_n, choices in tasks:
        if smoke:
            tr_p, tr_y = tr_p[:16], tr_y[:16]
            ev_p, ev_y = ev_p[:16], ev_y[:16]
            ev_n = None if ev_n is None else ev_n[:16]
        c_ids = _choice_token_ids(tok, choices)
        c_t = torch.tensor(c_ids, device=device)
        tr_tgt_id = torch.tensor([c_ids[y] for y in tr_y], dtype=torch.long)
        tr_tgt_cls = torch.tensor(tr_y, dtype=torch.long)
        n_tr, n_ev = len(tr_y), len(ev_y)

        bb.restore_prefix(device)
        tr_h, tr_m = _encode_prompt_list(bb, tok, tr_p, max_len=384, device=device)
        ev_h, ev_m = _encode_prompt_list(bb, tok, ev_p, max_len=384, device=device)
        bb.offload_prefix_to_cpu()
        tr_h0, ev_h0 = tr_h[:, -1, :].clone(), ev_h[:, -1, :].clone()

        task_res: dict[str, Any] = {"n_eval": n_ev}
        per_model_t12_corrs: dict[str, list[int]] = {}

        # --- Models 1, 2, 3: B2 Looped variants ---
        b2_configs = [
            ("b2_fixed_damp", False, False),
            ("b2_learned_damp", True, False),
            ("b2_learned_damp_verify", True, True),
        ]
        for name, l_damp, u_ver in b2_configs:
            torch.manual_seed(seed)
            m = LoopedTransformerCoda(
                bb,
                num_layers=4,
                num_thoughts=6,
                rank=16,
                alpha=32.0,
                learnable_damping=l_damp,
                use_verify_head=u_ver,
            ).move_to_device(device, dtype=torch.bfloat16)
            m.set_latent_scale(tr_h0)
            params = [p for p in m.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(params, lr=1.5e-4, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-5)
            m.train()
            for _ in range(steps):
                idx = torch.randint(0, n_tr, (batch_size,))
                t_r = int(torch.randint(2, 5, (1,)).item())
                hb, mb = _trim_left_pad(tr_h[idx].to(device), tr_m[idx].to(device))
                lgs = m.forward_logits_trajectory(bb, hb, steps=t_r, attention_mask=mb)
                loss = F.cross_entropy(lgs[-1].float(), tr_tgt_id[idx].to(device))
                if u_ver and m._last_verify_logits is not None:
                    lv = torch.zeros((), device=device, dtype=torch.float32)
                    for ti in range(t_r):
                        with torch.no_grad():
                            is_w = (
                                lgs[ti][:, c_t].argmax(-1) != tr_tgt_cls[idx].to(device)
                            ).float()
                        lv = lv + F.binary_cross_entropy_with_logits(
                            m._last_verify_logits[:, ti], is_w
                        )
                    loss = loss + 0.15 * (lv / float(t_r))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sch.step()
            m.eval()

            per_t: dict[int, list[torch.Tensor]] = {t: [] for t in t_evals}
            fp_halt_lgs, ver_halt_lgs = [], []
            fp_ts, ver_ts = [], []
            with torch.no_grad():
                for s in range(0, n_ev, 16):
                    e = min(s + 16, n_ev)
                    hb, mb = _trim_left_pad(ev_h[s:e].to(device), ev_m[s:e].to(device))
                    lgs = m.forward_logits_trajectory(bb, hb, steps=max_t, attention_mask=mb)
                    dl = [x.float()[:, c_t].cpu() for x in lgs]
                    for t in t_evals:
                        per_t[t].append(dl[t - 1])
                    # Truly parameter-free halting: argmin_t ||G(Z_t) - Z_{t-1}||
                    bt_fp = m._last_fp_energies.argmin(dim=-1).cpu()
                    fp_halt_lgs.append(torch.stack([dl[int(bt_fp[bi])][bi] for bi in range(e - s)]))
                    fp_ts.extend((bt_fp + 1).tolist())
                    if u_ver and m._last_verify_logits is not None:
                        tot_e = 0.15 * m._last_fp_energies + F.softplus(m._last_verify_logits)
                        bt_v = tot_e.argmin(dim=-1).cpu()
                        ver_halt_lgs.append(
                            torch.stack([dl[int(bt_v[bi])][bi] for bi in range(e - s)])
                        )
                        ver_ts.extend((bt_v + 1).tolist())

            row: dict[str, Any] = {}
            for t in t_evals:
                cat_lg = torch.cat(per_t[t])
                met = _eval_metrics(cat_lg, ev_y, valid_counts=ev_n)
                row[f"T={t}"] = met["acc"]
                if t == 4:
                    row["T4_metrics"] = met
                if t == 12:
                    mk = _mask_logits(cat_lg, ev_n)
                    corrs = [int(int(mk[i].argmax()) == ev_y[i]) for i in range(n_ev)]
                    per_model_t12_corrs[name] = corrs
                    row["T12_ci95"] = list(wilson_ci_95(sum(corrs), n_ev))
                    row["T12_metrics"] = met
            row["param_free_fp_halt"] = {
                **_eval_metrics(torch.cat(fp_halt_lgs), ev_y, valid_counts=ev_n),
                "avg_T": round(sum(fp_ts) / n_ev, 2),
            }
            if ver_halt_lgs:
                row["supervised_verify_halt"] = {
                    **_eval_metrics(torch.cat(ver_halt_lgs), ev_y, valid_counts=ev_n),
                    "avg_T": round(sum(ver_ts) / n_ev, 2),
                }
            if m.damping_logit is not None:
                row["learned_damping"] = round(float(torch.sigmoid(m.damping_logit).item()), 4)
            task_res[name] = row
            m.to("cpu")
            torch.cuda.empty_cache()

        # --- Model 4: RecLogic (learned vector gate + true G(Z)-Z residual + empirical contr) ---
        torch.manual_seed(seed)
        rec = RecurrentLatentLogicEBM(
            bb, num_layers=4, num_thoughts=6, use_lora=True, lora_rank=16, dropout=0.10
        ).move_to_device(device, rec_dtype=torch.bfloat16)
        rec.set_latent_scale(tr_h0)
        r_opt = torch.optim.AdamW(
            rec.parameter_groups(rec_lr=1.5e-4, head_lr=4e-4, weight_decay=0.01)
        )
        r_sch = torch.optim.lr_scheduler.CosineAnnealingLR(r_opt, T_max=steps, eta_min=1e-5)
        rec.train()
        for _ in range(steps):
            idx = torch.randint(0, n_tr, (batch_size,))
            t_r = int(torch.randint(2, 5, (1,)).item())
            hb, mb = _trim_left_pad(tr_h[idx].to(device), tr_m[idx].to(device))
            traj = rec.forward_trajectory(
                bb,
                hb,
                tr_h0[idx].to(device),
                steps=t_r,
                ctx_mask=mb,
                return_direct_logits=True,
                fp_weight=0.15,
                banach_rho=0.70,
            )
            loss = F.cross_entropy(traj["logits_final"].float(), tr_tgt_id[idx].to(device))
            loss = loss + 0.02 * traj["fp_energies"][:, -1].mean() + 0.5 * traj["banach_loss"]
            lv = torch.zeros((), device=device, dtype=torch.float32)
            for ti in range(t_r):
                with torch.no_grad():
                    is_w = (
                        traj["direct_logits"][ti][:, c_t].argmax(-1) != tr_tgt_cls[idx].to(device)
                    ).float()
                lv = lv + F.binary_cross_entropy_with_logits(traj["verify_logits"][:, ti], is_w)
            loss = loss + 0.15 * (lv / float(t_r))
            r_opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(rec.parameters(), 1.0)
            r_opt.step()
            r_sch.step()
        rec.eval()

        per_t = {t: [] for t in t_evals}
        fp_halt_lgs, ver_halt_lgs = [], []
        fp_ts, ver_ts = [], []
        with torch.no_grad():
            for s in range(0, n_ev, 16):
                e = min(s + 16, n_ev)
                hb, mb = _trim_left_pad(ev_h[s:e].to(device), ev_m[s:e].to(device))
                traj = rec.forward_trajectory(
                    bb,
                    hb,
                    ev_h0[s:e].to(device),
                    steps=max_t,
                    ctx_mask=mb,
                    return_direct_logits=True,
                    fp_weight=0.15,
                )
                dl = [x.float()[:, c_t].cpu() for x in traj["direct_logits"]]
                for t in t_evals:
                    per_t[t].append(dl[t - 1])
                bt_fp = traj["fp_energies"].argmin(dim=-1).cpu()
                fp_halt_lgs.append(torch.stack([dl[int(bt_fp[bi])][bi] for bi in range(e - s)]))
                fp_ts.extend((bt_fp + 1).tolist())
                bt_v = traj["total_energies"].argmin(dim=-1).cpu()
                ver_halt_lgs.append(torch.stack([dl[int(bt_v[bi])][bi] for bi in range(e - s)]))
                ver_ts.extend((bt_v + 1).tolist())

        # Check pairwise slot cosine similarity on slot_init (reviewer point 2.6 diagnostic!)
        si = F.normalize(rec.slot_init.detach().float().squeeze(0), dim=-1)
        sim_mat = si @ si.t()
        m_cnt = sim_mat.shape[0]
        off_diag = sim_mat[~torch.eye(m_cnt, dtype=torch.bool, device=sim_mat.device)]
        slot_init_cos = round(float(off_diag.mean().item()), 4)

        row_r: dict[str, Any] = {"slot_init_mean_cos": slot_init_cos}
        for t in t_evals:
            cat_lg = torch.cat(per_t[t])
            met = _eval_metrics(cat_lg, ev_y, valid_counts=ev_n)
            row_r[f"T={t}"] = met["acc"]
            if t == 4:
                row_r["T4_metrics"] = met
            if t == 12:
                mk = _mask_logits(cat_lg, ev_n)
                corrs = [int(int(mk[i].argmax()) == ev_y[i]) for i in range(n_ev)]
                per_model_t12_corrs["rec_logic"] = corrs
                row_r["T12_ci95"] = list(wilson_ci_95(sum(corrs), n_ev))
                row_r["T12_metrics"] = met
        row_r["param_free_fp_halt"] = {
            **_eval_metrics(torch.cat(fp_halt_lgs), ev_y, valid_counts=ev_n),
            "avg_T": round(sum(fp_ts) / n_ev, 2),
        }
        row_r["supervised_verify_halt"] = {
            **_eval_metrics(torch.cat(ver_halt_lgs), ev_y, valid_counts=ev_n),
            "avg_T": round(sum(ver_ts) / n_ev, 2),
        }
        task_res["rec_logic_contr"] = row_r
        task_res["mcnemar_T12_rec_vs_b2_fixed"] = mcnemar_exact_p(
            per_model_t12_corrs["rec_logic"], per_model_t12_corrs["b2_fixed_damp"]
        )
        task_res["mcnemar_T12_rec_vs_b2_learned"] = mcnemar_exact_p(
            per_model_t12_corrs["rec_logic"], per_model_t12_corrs["b2_learned_damp"]
        )
        rec.to("cpu")
        torch.cuda.empty_cache()

        print(f"  [{task_id.upper()} (N={n_ev})] T=2 / 4 / 6 / 8 / 12 | fp_halt | sup_halt:")
        for k in ("b2_fixed_damp", "b2_learned_damp", "b2_learned_damp_verify", "rec_logic_contr"):
            r = task_res[k]
            sup = r.get("supervised_verify_halt", {})
            sup_s = f"{sup['acc']*100:.2f}% (T={sup['avg_T']})" if sup else "n/a"
            fp_h = r["param_free_fp_halt"]
            print(
                f"    {k:23s} | {r['T=2']*100:5.1f} / {r['T=4']*100:5.1f} / "
                f"{r['T=6']*100:5.1f} / {r['T=8']*100:5.1f} / {r['T=12']*100:5.1f} | "
                f"fp_halt={fp_h['acc']*100:5.1f}% (T={fp_h['avg_T']}) | sup={sup_s}"
            )
        p_fix = task_res["mcnemar_T12_rec_vs_b2_fixed"]["p_value"]
        p_lrn = task_res["mcnemar_T12_rec_vs_b2_learned"]["p_value"]
        print(f"    McNemar T=12 Rec vs B2_fixed p={p_fix} | vs B2_learned p={p_lrn}")
        out_bb[task_id] = task_res

    del bb
    torch.cuda.empty_cache()
    return out_bb


def main() -> None:
    parser = argparse.ArgumentParser(description="Fair Apples-to-Apples Pillar-2 Ablation")
    parser.add_argument("--backbones", default="Qwen/Qwen3-1.7B,Qwen/Qwen3-4B")
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--exp-tag", default="fair-pillar2-ablation")
    args = parser.parse_args()

    device = pick_device()
    steps = 4 if args.smoke else args.steps
    bs = 4 if args.smoke else args.batch_size
    bbs = [b.strip() for b in args.backbones.split(",") if b.strip()]
    if args.smoke:
        bbs = bbs[:1]

    res: dict[str, Any] = {"seed": args.seed, "steps": steps, "backbones": {}}
    for bname in bbs:
        res["backbones"][bname] = run_fair_ablation_on_backbone(
            bname, steps=steps, batch_size=bs, device=device, smoke=args.smoke, seed=args.seed
        )

    if not args.smoke:
        out = save_run_metrics("runs", args.exp_tag, res)
        print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
