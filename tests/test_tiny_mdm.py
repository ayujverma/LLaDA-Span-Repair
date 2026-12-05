"""Tests for TinyMDM bidirectional contract, sliced lm_head, and memory discipline."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from sv_t2m.meter import BudgetExhaustedError, ForwardMeter
from sv_t2m.models.contract import MDMBatch, TokenSpec
from sv_t2m.models.tiny_mdm import TinyMDMConfig, build_tiny_adapter


def test_tiny_mdm_parameter_count_is_around_1m() -> None:
    adapter = build_tiny_adapter(seed=0, dtype=torch.float32)
    n_params = adapter.total_parameter_count()
    assert 900_000 <= n_params <= 1_200_000, f"unexpected param count: {n_params}"
    assert adapter.trainable_parameter_count() == n_params


def test_bidirectional_attention_sees_future_tokens() -> None:
    adapter = build_tiny_adapter(seed=1, dtype=torch.float64)
    adapter.model.eval()  # type: ignore[attr-defined]

    x1 = torch.tensor([[10, 20, 30, 40, 50, 60]], dtype=torch.long)
    x2 = torch.tensor([[10, 20, 30, 40, 50, 99]], dtype=torch.long)  # changed last token only
    attn = torch.ones_like(x1, dtype=torch.bool)

    with torch.no_grad():
        h1 = adapter.forward_hidden(x1, attn)
        h2 = adapter.forward_hidden(x2, attn)

    # Because attention is bidirectional (non-causal), position 0 depends on position 5.
    diff_pos0 = (h1[:, 0, :] - h2[:, 0, :]).abs().max().item()
    assert diff_pos0 > 1e-6


def test_padding_mask_isolates_real_tokens() -> None:
    adapter = build_tiny_adapter(seed=2, dtype=torch.float64)
    adapter.model.eval()  # type: ignore[attr-defined]

    pad = adapter.tokens.pad_token_id
    x1 = torch.tensor([[11, 22, 33, pad, pad]], dtype=torch.long)
    x2 = torch.tensor([[11, 22, 33, 777, 888]], dtype=torch.long)  # garbage in padded slots
    attn = torch.tensor([[True, True, True, False, False]], dtype=torch.bool)

    with torch.no_grad():
        h1 = adapter.forward_hidden(x1, attn)
        h2 = adapter.forward_hidden(x2, attn)

    assert torch.allclose(h1[:, :3, :], h2[:, :3, :], atol=1e-12, rtol=1e-12)
    assert torch.all(h1[:, 3:, :] == 0)
    assert torch.all(h2[:, 3:, :] == 0)


def test_unshifted_alignment_and_copy_over_contract() -> None:
    tokens = TokenSpec(mask_token_id=10, pad_token_id=11, eos_token_id=12, vocab_size=16)
    input_ids = torch.tensor([[1, 2, 10, 4, 10, 11]], dtype=torch.long)
    attn = torch.tensor([[True, True, True, True, True, False]], dtype=torch.bool)
    prompt = torch.tensor([[True, True, False, False, False, False]], dtype=torch.bool)
    resp = torch.tensor([[False, False, True, True, True, False]], dtype=torch.bool)
    batch = MDMBatch(input_ids=input_ids, attention_mask=attn, prompt_mask=prompt, response_mask=resp)

    cand = torch.tensor([[9, 9, 3, 9, 5, 9]], dtype=torch.long)
    updated = batch.copy_over(cand, tokens.mask_token_id)
    # Only positions 2 and 4 (masked response positions) should change.
    expected = torch.tensor([[1, 2, 3, 4, 5, 11]], dtype=torch.long)
    assert torch.equal(updated, expected)


def test_mdm_batch_rejects_invalid_masks() -> None:
    x = torch.tensor([[1, 2, 3]], dtype=torch.long)
    attn = torch.tensor([[True, True, False]], dtype=torch.bool)
    prompt = torch.tensor([[True, True, False]], dtype=torch.bool)
    resp = torch.tensor([[False, True, False]], dtype=torch.bool)  # overlaps prompt at idx 1
    with pytest.raises(ValueError, match="disjoint"):
        MDMBatch(input_ids=x, attention_mask=attn, prompt_mask=prompt, response_mask=resp)

    resp_on_pad = torch.tensor([[False, False, True]], dtype=torch.bool)
    with pytest.raises(ValueError, match="padded"):
        MDMBatch(input_ids=x, attention_mask=attn, prompt_mask=prompt, response_mask=resp_on_pad)


def test_sliced_lm_head_matches_full_ce_and_never_materializes_full_logits() -> None:
    adapter = build_tiny_adapter(seed=3, dtype=torch.float64)
    adapter.model.train()  # type: ignore[attr-defined]

    gen = torch.Generator().manual_seed(42)
    bsz, seq_len = 2, 16
    targets = torch.randint(0, 500, (bsz, seq_len), generator=gen)
    loss_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    loss_mask[0, [2, 5, 11]] = True
    loss_mask[1, [0, 7, 8, 15]] = True
    input_ids = targets.clone()
    input_ids[loss_mask] = adapter.tokens.mask_token_id
    attn = torch.ones((bsz, seq_len), dtype=torch.bool)

    # Reference full-sequence logits & gradients.
    full_logits = adapter.model(input_ids, attn)  # type: ignore[operator]
    ref_loss = F.cross_entropy(full_logits[loss_mask].float(), targets[loss_mask], reduction="mean")
    ref_grads = torch.autograd.grad(ref_loss, list(adapter.model.parameters()), allow_unused=True)  # type: ignore[attr-defined]

    # Spy on lm_head input shape during sliced_masked_ce to verify [N_sel, D] only.
    seen_shapes: list[tuple[int, ...]] = []
    orig_lm_head_forward = adapter.model.lm_head.forward  # type: ignore[attr-defined]

    def spy_forward(inp: torch.Tensor) -> torch.Tensor:
        seen_shapes.append(tuple(inp.shape))
        return orig_lm_head_forward(inp)

    adapter.model.lm_head.forward = spy_forward  # type: ignore[attr-defined]
    try:
        hidden = adapter.forward_hidden(input_ids, attn)
        sliced_loss = adapter.sliced_masked_ce(hidden, targets, loss_mask, reduction="mean")
        sliced_grads = torch.autograd.grad(
            sliced_loss,
            list(adapter.model.parameters()),  # type: ignore[attr-defined]
            allow_unused=True,
        )
    finally:
        adapter.model.lm_head.forward = orig_lm_head_forward  # type: ignore[attr-defined]

    assert seen_shapes == [(int(loss_mask.sum().item()), adapter.hidden_size)]
    assert torch.allclose(sliced_loss, ref_loss, atol=1e-12, rtol=1e-12)
    for rg, sg in zip(ref_grads, sliced_grads):
        assert (rg is None) == (sg is None)
        if rg is not None and sg is not None:
            assert torch.allclose(sg, rg, atol=1e-11, rtol=1e-11)

    # Also verify chunked sliced_masked_ce produces identical loss & gradients.
    hidden2 = adapter.forward_hidden(input_ids, attn)
    chunked_loss = adapter.sliced_masked_ce(hidden2, targets, loss_mask, reduction="mean", chunk_size=3)
    assert torch.allclose(chunked_loss, ref_loss, atol=1e-12, rtol=1e-12)


def test_sliced_ce_empty_mask_safe_backward() -> None:
    adapter = build_tiny_adapter(seed=4, dtype=torch.float32)
    adapter.model.train()  # type: ignore[attr-defined]
    x = torch.randint(0, 100, (2, 8))
    empty_mask = torch.zeros((2, 8), dtype=torch.bool)
    hidden = adapter.forward_hidden(x)
    loss = adapter.sliced_masked_ce(hidden, x, empty_mask)
    assert loss.item() == 0.0
    loss.backward()


def test_gradient_checkpointing_matches_standard_gradients() -> None:
    a_std = build_tiny_adapter(seed=5, dtype=torch.float64, gradient_checkpointing=False)
    a_ckpt = build_tiny_adapter(seed=5, dtype=torch.float64, gradient_checkpointing=True)
    a_std.model.train()  # type: ignore[attr-defined]
    a_ckpt.model.train()  # type: ignore[attr-defined]

    x = torch.randint(0, 100, (2, 12))
    mask = torch.zeros((2, 12), dtype=torch.bool)
    mask[:, 6:] = True
    inp = x.clone()
    inp[mask] = a_std.tokens.mask_token_id

    l_std = a_std.sliced_masked_ce(a_std.forward_hidden(inp), x, mask)
    l_std.backward()
    l_ckpt = a_ckpt.sliced_masked_ce(a_ckpt.forward_hidden(inp), x, mask)
    l_ckpt.backward()

    assert torch.allclose(l_std, l_ckpt, atol=1e-12, rtol=1e-12)
    for p1, p2 in zip(a_std.model.parameters(), a_ckpt.model.parameters()):  # type: ignore[attr-defined]
        assert p1.grad is not None and p2.grad is not None
        assert torch.allclose(p1.grad, p2.grad, atol=1e-11, rtol=1e-11)


def test_adapter_meter_integration_and_no_grad_pass1_pattern() -> None:
    adapter = build_tiny_adapter(seed=6, dtype=torch.float32)
    meter = ForwardMeter(budget=2)

    x = torch.randint(0, 100, (2, 10))
    mask = torch.zeros((2, 10), dtype=torch.bool)
    mask[:, 5:] = True

    # Pass 1: no_grad rollout (1 NFE)
    with torch.no_grad():
        h1 = adapter.forward_hidden(x, meter=meter, tag="draft")
        _ = adapter.logits_at(h1, mask)  # 0 extra NFEs
    assert h1.requires_grad is False
    assert meter.step_nfes == 1

    # Pass 2: training backward (1 NFE)
    h2 = adapter.forward_hidden(x, meter=meter, tag="train")
    loss = adapter.sliced_masked_ce(h2, x, mask)
    loss.backward()
    assert meter.step_nfes == 2

    # Next forward exceeds budget=2 and raises before running model.
    with pytest.raises(BudgetExhaustedError):
        adapter.forward_hidden(x, meter=meter, tag="overflow")


def test_tiny_config_validation() -> None:
    with pytest.raises(ValueError):
        TinyMDMConfig(hidden_size=128, num_attention_heads=3)
    with pytest.raises(ValueError):
        TinyMDMConfig(num_attention_heads=4, num_key_value_heads=3)
