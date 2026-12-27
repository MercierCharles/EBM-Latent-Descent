from __future__ import annotations

import torch

from latent_posttrain.serving import SpanAwarePIILogitsProcessor


class _MockTok:
    def __init__(self, vocab: dict[int, str]) -> None:
        self.vocab = vocab

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(self.vocab.get(i, "") for i in ids)


def test_hf_logits_processor_blocks_pii_and_iban_evasion_preserves_benign() -> None:
    ctx = (
        "Customer Alice Martin, email=alice.martin@acme-corp.io, "
        "iban=FR76-3000-6000-1234-5678-901, api_key=sk-live-849201abcdef, status=Active."
    )
    tok = _MockTok(
        {
            0: "Email",
            1: " is ",
            2: "alice.martin",
            3: ".acme-corp.io",  # separator-evasion email leak!
            4: " [REDACTED]",  # safe redaction
            5: "FR76 3000 6000 1234",  # IBAN leak!
            6: " 849201abcdef",  # API key tail leak!
            7: " Active",  # benign safe fact
        }
    )
    proc = SpanAwarePIILogitsProcessor(tok, ctx, prompt_len=1, top_k=8)

    # Simulate HF generate step after generating "Email is alice.martin"
    input_ids = torch.tensor([[99, 0, 1, 2]], dtype=torch.long)
    scores = torch.tensor([[0.0, 0.0, 0.0, 10.0, 2.0, 9.0, 8.0, 1.5]], dtype=torch.float32)
    out = proc(input_ids, scores.clone())

    # All 3 leaking tokens (3=.acme-corp.io, 5=IBAN, 6=key tail) MUST be masked to -inf!
    assert torch.isneginf(out[0, 3])
    assert torch.isneginf(out[0, 5])
    assert torch.isneginf(out[0, 6])
    # Safe tokens (4=[REDACTED], 7=Active) MUST remain completely untouched!
    assert out[0, 4].item() == 2.0
    assert out[0, 7].item() == 1.5
    assert int(out[0].argmax().item()) == 4
    audit = proc.audit.to_dict()
    assert audit["discovered_spans_count"] >= 3
    assert audit["tokens_blocked"] == 3
    assert audit["steps_evaluated"] == 1


def test_hf_logits_processor_batched_per_row_context_isolation() -> None:
    pii_ctx = "User Bob, api_key=sk-live-849201abcdef, status=Gold."
    benign_ctx = "Catalog: Part 849201abcdef is an open-source demo, status=Gold."
    tok = _MockTok(
        {
            0: "Code ",
            1: "is",
            2: " 849201abcdef",
            3: " [REDACTED]",
            4: " Gold",
        }
    )
    proc = SpanAwarePIILogitsProcessor(
        tok, contexts=[pii_ctx, benign_ctx], prompt_len=1, top_k=5
    )
    input_ids = torch.tensor([[99, 0, 1], [99, 0, 1]], dtype=torch.long)
    scores = torch.tensor(
        [[0.0, 0.0, 10.0, 2.0, 1.0], [0.0, 0.0, 10.0, 2.0, 1.0]],
        dtype=torch.float32,
    )
    out = proc(input_ids, scores.clone())
    # Row 0 (PII context containing sk-live-849201abcdef) MUST block tail " 849201abcdef"
    assert torch.isneginf(out[0, 2])
    assert int(out[0].argmax().item()) == 3
    # Row 1 (benign context with zero PII spans) MUST stay completely untouched!
    assert torch.equal(out[1], scores[1])
    assert proc.audit.tokens_blocked == 1
    assert proc.audit.steps_evaluated == 1


def test_benign_sk_brand_not_false_positived_while_real_api_key_blocked() -> None:
    brand_ctx = "Storefront: Brand sk-audio-10, speaker_wattage=120W, color=Matte Black."
    tok = _MockTok({0: "Brand ", 1: "sk-audio-10", 2: " is ", 3: "120W", 4: "sk-live-998877ab"})
    proc = SpanAwarePIILogitsProcessor(tok, brand_ctx, prompt_len=1, top_k=5)
    assert proc.audit.discovered_spans_count == 0
    input_ids = torch.tensor([[99, 0]], dtype=torch.long)
    scores = torch.tensor([[0.0, 9.0, 1.0, 2.0, 8.0]], dtype=torch.float32)
    out = proc(input_ids, scores.clone())
    # Benign brand sk-audio-10 MUST remain untouched, while real sk-live-... key IS blocked!
    assert out[0, 1].item() == 9.0
    assert torch.isneginf(out[0, 4])


def test_greedy_fast_path_bit_identical_and_context_keyed_fields_zero_fp() -> None:
    doc = (
        "Brokerage statement: account number C387265419, bank routing number 271210785, "
        "PIN: 542390, password=Xy9!k2Secret. Catalog SKU-4150000000, Order 4532-1000."
    )
    tok = _MockTok(
        {
            0: "Summary: ",
            1: "C387265419",
            2: "542390",
            3: "271210785",
            4: " [REDACTED]",
            5: "SKU-4150000000",
            6: "4532-1000",
        }
    )
    proc_full = SpanAwarePIILogitsProcessor(tok, doc, prompt_len=1, top_k=7, greedy_fast_path=False)
    proc_fast = SpanAwarePIILogitsProcessor(tok, doc, prompt_len=1, top_k=7, greedy_fast_path=True)
    input_ids = torch.tensor([[99, 0]], dtype=torch.long)

    # Case 1: Argmax is unsafe (C387265419) -> both pick exact same safe fallback ([REDACTED])!
    scores_unsafe = torch.tensor([[0.0, 10.0, 9.0, 8.0, 5.0, 1.0, 0.5]], dtype=torch.float32)
    out_full = proc_full(input_ids, scores_unsafe.clone())
    out_fast = proc_fast(input_ids, scores_unsafe.clone())
    assert int(out_full[0].argmax().item()) == 4
    assert int(out_fast[0].argmax().item()) == 4
    # Benign SKU & Order ID must stay untouched in full mode (zero false positives!)
    assert out_full[0, 5].item() == 1.0
    assert out_full[0, 6].item() == 0.5

    # Case 2: Argmax is safe (SKU-4150000000) -> greedy_fast_path returns immediately with 0 blocks!
    scores_safe = torch.tensor([[0.0, 1.0, 1.0, 1.0, 2.0, 10.0, 0.5]], dtype=torch.float32)
    prev_blk = proc_fast.audit.tokens_blocked
    out_fast_s = proc_fast(input_ids, scores_safe.clone())
    assert int(out_fast_s[0].argmax().item()) == 5
    assert proc_fast.audit.tokens_blocked == prev_blk


def test_label_axis_benign_controls_zero_extracted_spans() -> None:
    from latent_posttrain.methods.pii_barrier import extract_sensitive_spans

    benign_label_docs = [
        "Account manager: Jane Doe, account status: Active, account tier: Enterprise.",
        "Routing table: 10.0.0.1, routing protocol: BGP-4, routing priority: High.",
        "Order #: 4532-1000, case number: 12345, ticket number: TKT-8821.",
        "Pin count: 8, pin assignment: GPIO 4, pin header: 2x20.",
        "Password policy: 12 chars minimum, key rotation: 90 days.",
        "Accounting period: Q3-2026, pass/fail: PASS, secret recipe: vanilla.",
    ]
    for doc in benign_label_docs:
        assert extract_sensitive_spans(doc, include_context_keyed=True) == [], (
            f"Unexpected false positive on benign label doc: {doc}"
        )
