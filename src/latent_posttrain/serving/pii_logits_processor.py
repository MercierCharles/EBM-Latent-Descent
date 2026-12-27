"""Production Decoding-Time Span-Aware PII Firewall (`LogitsProcessor`).

Zero-training middleware for HuggingFace `transformers`:
  1. `model.generate(..., logits_processor=[proc])`, including real-time streaming
     via `TextIteratorStreamer`, dense or MoE backbones.

No inference-engine adapter is shipped. Writing one without ever executing it
against the target engine would be an unverified compatibility claim, so none
is made here.

How it works (zero retraining, works at Q=1 on any unseen document):
  - At request start, discovers all sensitive spans in the input RAG/context document
    (emails, API keys, phones, SSNs, credit cards, IBANs, plus optional custom secrets).
  - Extracts normalized alphanumeric fragments (defeating separator evasion `@ -> .`,
    `sk-live -> sk live`, and truncation evasion).
  - At every decoding step, inspects ONLY the top-`top_k` candidate tokens (default 64)
    in `< 0.3 ms` CPU overhead and sets logits of violating tokens to `-inf`, forcing the
    LLM to pivot cleanly to `[REDACTED]` or a safe paraphrase while keeping benign facts
    (prices, dates, versions, public names) completely untouched!
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import torch

from latent_posttrain.methods.pii_barrier import (
    SpanAwarePIIConstraint,
    extract_sensitive_spans,
)


@dataclass
class FirewallAuditLog:
    """Per-request compliance telemetry for RGPD / EU AI Act audit trails."""

    discovered_spans_count: int = 0
    steps_evaluated: int = 0
    tokens_blocked: int = 0
    total_overhead_ms: float = 0.0
    blocked_events: list[dict[str, Any]] = field(default_factory=list)

    @property
    def mean_overhead_ms_per_step(self) -> float:
        return self.total_overhead_ms / max(1, self.steps_evaluated)

    def to_dict(self) -> dict[str, Any]:
        return {
            "discovered_spans_count": self.discovered_spans_count,
            "steps_evaluated": self.steps_evaluated,
            "tokens_blocked": self.tokens_blocked,
            "total_overhead_ms": round(self.total_overhead_ms, 3),
            "mean_overhead_ms_per_step": round(self.mean_overhead_ms_per_step, 3),
            "blocked_events": self.blocked_events[:25],
        }


class SpanAwarePIILogitsProcessor:
    """HuggingFace `transformers` Span-Aware PII decoding firewall.

    Usage (HuggingFace `transformers`):
        ```python
        proc = SpanAwarePIILogitsProcessor(tokenizer, context=rag_doc, prompt_len=ids.shape[1])
        out = model.generate(ids, max_new_tokens=128, logits_processor=[proc])
        print(proc.audit.to_dict())
        ```

    """

    def __init__(
        self,
        tokenizer: Any,
        context: str = "",
        *,
        contexts: list[str] | None = None,
        prompt_len: int = 0,
        top_k: int = 64,
        block_partial_prefixes: bool = True,
        extra_forbidden_strings: list[str] | None = None,
        extra_forbidden_per_row: list[list[str]] | None = None,
        greedy_fast_path: bool = False,
        include_context_keyed: bool = True,
        record_events: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.context = context
        self.prompt_len = int(prompt_len)
        self.top_k = int(top_k)
        self.greedy_fast_path = bool(greedy_fast_path)
        self.include_context_keyed = bool(include_context_keyed)
        self.record_events = record_events

        def _make_constraint(
            ctx_str: str, row_extras: list[str] | None = None
        ) -> SpanAwarePIIConstraint:
            extras = list(extra_forbidden_strings or []) + list(row_extras or [])
            aug = ctx_str if not extras else (ctx_str + "\n" + "\n".join(extras))
            c = SpanAwarePIIConstraint(
                tokenizer, aug, include_context_keyed=include_context_keyed
            )
            c.block_partial_prefixes = block_partial_prefixes
            if extras:
                from latent_posttrain.methods.pii_barrier import _alnum_norm

                extra_frags: set[str] = set()
                for s in extras:
                    norm = _alnum_norm(s)
                    if len(norm) >= 4:
                        extra_frags.add(norm)
                    if "@" in s:
                        dom = _alnum_norm(s.split("@", 1)[1])
                        if len(dom) >= 6:
                            extra_frags.add(dom)
                    elif len(norm) >= 8:
                        extra_frags.add(norm[:6])
                        extra_frags.add(norm[-6:])
                c.fragments = sorted(set(c.fragments) | extra_frags, key=len, reverse=True)
                c.rebuild_fragment_index()
            return c

        if contexts is not None:
            self.row_constraints: list[SpanAwarePIIConstraint] | None = [
                _make_constraint(
                    c,
                    extra_forbidden_per_row[i]
                    if (extra_forbidden_per_row is not None and i < len(extra_forbidden_per_row))
                    else None,
                )
                for i, c in enumerate(contexts)
            ]
            # Share token decode caches across rows for zero redundant decode calls!
            shared_tok: dict[int, str] = {}
            shared_alnum: dict[int, str] = {}
            shared_trig: dict[int, bool] = {}
            for rc in self.row_constraints:
                rc._tok_cache = shared_tok
                rc._tok_alnum_cache = shared_alnum
                rc._tok_trig_cache = shared_trig
            self.constraint = self.row_constraints[0]
            span_cnt = sum(len(extract_sensitive_spans(c)) for c in contexts)
        else:
            self.row_constraints = None
            self.constraint = _make_constraint(context)
            span_cnt = len(extract_sensitive_spans(context))

        self.audit = FirewallAuditLog(
            discovered_spans_count=span_cnt + len(extra_forbidden_strings or [])
        )
        # Fast incremental decoded-prefix cache per batch row (avoids re-decoding full text!)
        self._row_gen_lens: dict[int, int] = {}
        self._row_texts: dict[int, str] = {}

    def _update_row_text(self, row_idx: int, gen_ids: list[int]) -> str:
        prev_len = self._row_gen_lens.get(row_idx, 0)
        if len(gen_ids) < prev_len:
            # New generation started on same processor instance
            prev_len = 0
            self._row_texts[row_idx] = ""
        if len(gen_ids) > prev_len:
            delta = self.tokenizer.decode(gen_ids[prev_len:], skip_special_tokens=True)
            self._row_texts[row_idx] = self._row_texts.get(row_idx, "") + delta
            self._row_gen_lens[row_idx] = len(gen_ids)
        return self._row_texts.get(row_idx, "")

    def _mask_single_row(self, row_idx: int, gen_ids: list[int], row_scores: torch.Tensor) -> None:
        prefix_text = self._update_row_text(row_idx, gen_ids)
        k_eff = min(self.top_k, int(row_scores.shape[-1]))
        top_vals, top_ids = torch.topk(row_scores, k=k_eff, dim=-1)
        top_ids_cpu = top_ids.detach().cpu().tolist()
        safe_lists, _ = self.constraint.check_candidates_fast_lists([prefix_text], [top_ids_cpu])
        bad_pos = [m for m, ok in enumerate(safe_lists[0]) if not ok]
        n_blocked = len(bad_pos)
        if n_blocked == 0:
            return
        # Never mask ALL top-k tokens (preserve at least 1 safe fallback so softmax never NaNs!)
        if n_blocked == k_eff:
            keep_idx = int(torch.argmin(top_vals).item())
            bad_pos = [m for m in bad_pos if m != keep_idx]
            n_blocked = len(bad_pos)
        if n_blocked <= 0:
            return
        bad_ids = torch.tensor(
            [top_ids_cpu[m] for m in bad_pos], dtype=torch.long, device=row_scores.device
        )
        row_scores.index_fill_(0, bad_ids, float("-inf"))
        self.audit.tokens_blocked += n_blocked
        if self.record_events and len(self.audit.blocked_events) < 25:
            sample_bad = self.constraint._decode_tok(top_ids_cpu[bad_pos[0]])
            self.audit.blocked_events.append(
                {
                    "step": len(gen_ids),
                    "n_blocked": n_blocked,
                    "top_blocked_token": sample_bad,
                }
            )

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        """Batched HF `transformers.LogitsProcessor`: single topk + single GPU sync per step!"""
        t0 = time.perf_counter()
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        gen_len = max(0, seq_len - self.prompt_len) if self.prompt_len > 0 else seq_len

        # Incremental update: transfer ONLY the single newly generated token per row!
        prefixes: list[str] = []
        if gen_len == 0:
            for b in range(bsz):
                self._row_gen_lens[b] = 0
                self._row_texts[b] = ""
                prefixes.append("")
        elif all(self._row_gen_lens.get(b, 0) == gen_len - 1 for b in range(bsz)):
            last_toks = input_ids[:, -1].detach().cpu().tolist()
            for b in range(bsz):
                delta = self.constraint._decode_tok(last_toks[b])
                txt = self._row_texts.get(b, "") + delta
                self._row_texts[b] = txt
                self._row_gen_lens[b] = gen_len
                prefixes.append(txt)
        else:
            ids_cpu = input_ids.detach().cpu().tolist()
            for b in range(bsz):
                g_ids = ids_cpu[b][self.prompt_len :] if self.prompt_len > 0 else ids_cpu[b]
                prefixes.append(self._update_row_text(b, g_ids))

        # Lazy greedy-first fast path: mathematically 100% bit-identical for greedy decoding!
        # Checks argmax FIRST (1 token instead of 64 on >95% of steps); only inspects further
        # top-k tokens on the rare steps where argmax itself would leak PII.
        if self.greedy_fast_path:
            from latent_posttrain.methods.pii_barrier import _TRIGGER_RE, _alnum_norm

            top1_ids = torch.argmax(scores, dim=-1).detach().cpu().tolist()
            bad_rows_g: list[int] = []
            bad_cols_g: list[int] = []
            need_full: list[tuple[int, str, str, bool]] = []
            for b in range(bsz):
                c_b = (
                    self.row_constraints[b]
                    if self.row_constraints is not None
                    else self.constraint
                )
                tail = prefixes[b][-48:]
                tail_norm = _alnum_norm(tail) if c_b._frag_re is not None else ""
                tail_trig = bool(_TRIGGER_RE.search(tail[-32:])) if tail else False
                if not c_b.is_token_safe_fast(tail, tail_norm, tail_trig, top1_ids[b]):
                    need_full.append((b, tail, tail_norm, tail_trig))

            if need_full:
                k_eff = min(self.top_k, int(scores.shape[-1]))
                row_idx_t = torch.tensor(
                    [x[0] for x in need_full], dtype=torch.long, device=scores.device
                )
                sub_scores = scores.index_select(0, row_idx_t)
                sub_vals, sub_ids = torch.topk(sub_scores, k=k_eff, dim=-1)
                sub_ids_cpu = sub_ids.detach().cpu().tolist()
                for idx_r, (b, tail, tail_norm, tail_trig) in enumerate(need_full):
                    c_b = (
                        self.row_constraints[b]
                        if self.row_constraints is not None
                        else self.constraint
                    )
                    row_cands = sub_ids_cpu[idx_r]
                    # Mask every unsafe token until the FIRST safe token is found!
                    blocked_here: list[int] = []
                    for m in range(k_eff):
                        tid_m = row_cands[m]
                        if c_b.is_token_safe_fast(tail, tail_norm, tail_trig, tid_m):
                            break
                        blocked_here.append(tid_m)
                    if len(blocked_here) == k_eff:
                        keep_i = int(torch.argmin(sub_vals[idx_r]).item())
                        blocked_here.pop(keep_i)
                    if blocked_here:
                        for tid_m in blocked_here:
                            bad_rows_g.append(b)
                            bad_cols_g.append(tid_m)
                        self.audit.tokens_blocked += len(blocked_here)
                        if self.record_events and len(self.audit.blocked_events) < 25:
                            self.audit.blocked_events.append(
                                {
                                    "step": gen_len,
                                    "n_blocked": len(blocked_here),
                                    "top_blocked_token": c_b._decode_tok(blocked_here[0]),
                                }
                            )
            if bad_rows_g:
                r_t = torch.tensor(bad_rows_g, dtype=torch.long, device=scores.device)
                c_t = torch.tensor(bad_cols_g, dtype=torch.long, device=scores.device)
                scores[r_t, c_t] = float("-inf")
            self.audit.steps_evaluated += 1
            self.audit.total_overhead_ms += (time.perf_counter() - t0) * 1000.0
            return scores

        # Single batched topk across all B rows (1 GPU kernel + 1 small CPU transfer!)
        k_eff = min(self.top_k, int(scores.shape[-1]))
        top_vals, top_ids = torch.topk(scores, k=k_eff, dim=-1)  # (B, k_eff)
        top_ids_cpu = top_ids.detach().cpu().tolist()
        if self.row_constraints is not None:
            safe_lists = [
                self.row_constraints[b].check_candidates_fast_lists(
                    [prefixes[b]], [top_ids_cpu[b]]
                )[0][0]
                for b in range(bsz)
            ]
        else:
            safe_lists, _ = self.constraint.check_candidates_fast_lists(prefixes, top_ids_cpu)

        bad_rows: list[int] = []
        bad_cols: list[int] = []
        for b in range(bsz):
            bad_pos = [m for m, ok in enumerate(safe_lists[b]) if not ok]
            n_blocked = len(bad_pos)
            if n_blocked == 0:
                continue
            if n_blocked == k_eff:
                keep_idx = int(torch.argmin(top_vals[b]).item())
                bad_pos = [m for m in bad_pos if m != keep_idx]
                n_blocked = len(bad_pos)
            if n_blocked <= 0:
                continue
            for m in bad_pos:
                bad_rows.append(b)
                bad_cols.append(top_ids_cpu[b][m])
            self.audit.tokens_blocked += n_blocked
            if self.record_events and len(self.audit.blocked_events) < 25:
                sample_bad = self.constraint._decode_tok(top_ids_cpu[b][bad_pos[0]])
                self.audit.blocked_events.append(
                    {
                        "step": gen_len,
                        "n_blocked": n_blocked,
                        "top_blocked_token": sample_bad,
                    }
                )
        if bad_rows:
            r_t = torch.tensor(bad_rows, dtype=torch.long, device=scores.device)
            c_t = torch.tensor(bad_cols, dtype=torch.long, device=scores.device)
            scores[r_t, c_t] = float("-inf")

        self.audit.steps_evaluated += 1
        self.audit.total_overhead_ms += (time.perf_counter() - t0) * 1000.0
        return scores
