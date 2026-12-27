from __future__ import annotations

import torch

from latent_posttrain.quant import (
    _AWQ_SHIFTS,
    AWQLinear,
    fake_quantize_weight_group,
    unpack_awq_int4,
)


def test_awq_int4_pack_unpack_exact_roundtrip() -> None:
    torch.manual_seed(0)
    in_f, out_f, g = 256, 64, 128
    # Build random 4-bit integer weights & zeros in [0, 15]
    w_true_int = torch.randint(0, 16, (in_f, out_f), dtype=torch.int32)
    z_true_int = torch.randint(0, 16, (in_f // g, out_f), dtype=torch.int32)
    scales = torch.rand((in_f // g, out_f), dtype=torch.bfloat16) * 0.1 + 0.01

    shifts = torch.tensor(_AWQ_SHIFTS, dtype=torch.int32)
    qweight = (w_true_int.reshape(in_f, out_f // 8, 8) << shifts).sum(dim=-1).to(torch.int32)
    qzeros = (z_true_int.reshape(in_f // g, out_f // 8, 8) << shifts).sum(dim=-1).to(torch.int32)

    w_deq = unpack_awq_int4(qweight, qzeros, scales, group_size=g, out_dtype=torch.bfloat16)
    expected = (
        (
            (w_true_int.reshape(in_f // g, g, out_f) - z_true_int.unsqueeze(1)).to(torch.bfloat16)
            * scales.unsqueeze(1)
        )
        .reshape(in_f, out_f)
        .t()
    )
    assert torch.allclose(w_deq, expected, atol=1e-5)

    layer = AWQLinear(in_f, out_f, group_size=g, dtype=torch.bfloat16)
    layer.qweight.copy_(qweight)
    layer.qzeros.copy_(qzeros)
    layer.scales.copy_(scales)
    x = torch.randn(3, in_f, dtype=torch.bfloat16)
    y_awq = layer(x)
    y_dense = layer.to_dense_linear()(x)
    assert torch.allclose(y_awq, y_dense, atol=1e-4)


def test_group_weight_only_quantization_accuracy() -> None:
    torch.manual_seed(1)
    w = torch.randn(64, 256, dtype=torch.bfloat16)
    w4 = fake_quantize_weight_group(w, bits=4, group_size=128)
    w3 = fake_quantize_weight_group(w, bits=3, group_size=128)
    err4 = (w - w4).float().abs().mean().item()
    err3 = (w - w3).float().abs().mean().item()
    assert err4 < err3 < 0.25
