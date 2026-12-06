"""Tiny-model gradient tests for SpanDetectorHead (g_m), L_det, and PRISMTokenProbe."""

from __future__ import annotations

import torch

from sv_t2m.detector import (
    PRISMTokenProbe,
    SpanDetectorConfig,
    SpanDetectorHead,
    draft_error_probability,
    span_bce_loss,
)
from sv_t2m.meter import ForwardMeter
from sv_t2m.models.contract import MDMBatch
from sv_t2m.models.tiny_mdm import build_tiny_adapter
from sv_t2m.sampling import SpanT2MConfig, SpanT2MSampler, partition_response_spans


def test_l_det_exact_logit_gradient_and_zero_lm_head_gradient() -> None:
    for pooling in ("mil", "mean_max"):
        adapter = build_tiny_adapter(seed=0, dtype=torch.float64)
        adapter.model.train()  # type: ignore[attr-defined]
        head = SpanDetectorHead(
            SpanDetectorConfig(hidden_size=adapter.hidden_size, mlp_hidden=32, pooling=pooling, dropout=0.0)
        ).to(dtype=torch.float64)

        bsz, seq_len = 2, 16
        x = torch.randint(0, 100, (bsz, seq_len))
        attn = torch.ones((bsz, seq_len), dtype=torch.bool)
        resp = torch.zeros((bsz, seq_len), dtype=torch.bool)
        resp[:, 4:] = True
        spans = partition_response_spans(resp, span_len=4)  # 3 spans per row -> 6 spans total

        hidden = adapter.forward_hidden(x, attention_mask=attn)
        logits_per_row = head.forward_logits(hidden, spans)
        for t in logits_per_row:
            t.retain_grad()

        labels_per_row = [
            torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64),
            torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64),
        ]
        loss = span_bce_loss(logits_per_row, labels_per_row)
        loss.backward()

        # Exact math: dL_det / ds_m = (sigmoid(s_m) - e_m) / M
        flat_logits = torch.cat([t.detach() for t in logits_per_row], dim=0)
        flat_labels = torch.cat(labels_per_row, dim=0)
        expected_grad = (torch.sigmoid(flat_logits) - flat_labels) / float(flat_labels.numel())
        actual_grad = torch.cat([t.grad for t in logits_per_row if t.grad is not None], dim=0)
        assert torch.allclose(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)

        # Zero vocabulary LM-head gradient on L_det!
        assert adapter.model.lm_head.weight.grad is None  # type: ignore[attr-defined]
        # Trunk & detector head both receive gradients.
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in head.parameters())
        assert adapter.model.embed_tokens.weight.grad is not None  # type: ignore[attr-defined]


def test_span_detector_head_integrates_with_span_t2m_at_zero_extra_nfes() -> None:
    adapter = build_tiny_adapter(seed=1, dtype=torch.float32)
    adapter.model.eval()  # type: ignore[attr-defined]
    head = SpanDetectorHead(SpanDetectorConfig(hidden_size=adapter.hidden_size, mlp_hidden=32))
    head.eval()

    bsz, seq_len = 2, 20
    mask_id = adapter.tokens.mask_token_id
    input_ids = torch.full((bsz, seq_len), mask_id, dtype=torch.long)
    input_ids[:, :4] = torch.tensor([1, 2, 3, 4])
    attn = torch.ones((bsz, seq_len), dtype=torch.bool)
    prompt = torch.zeros((bsz, seq_len), dtype=torch.bool)
    prompt[:, :4] = True
    resp = torch.zeros((bsz, seq_len), dtype=torch.bool)
    resp[:, 4:] = True
    batch = MDMBatch(input_ids=input_ids, attention_mask=attn, prompt_mask=prompt, response_mask=resp)

    meter = ForwardMeter(budget=12)
    sampler = SpanT2MSampler(
        SpanT2MConfig(
            total_budget=12,
            draft_nfes=8,
            span_len=4,
            top_k_spans=1,
            threshold=0.0,
            regen_steps_per_round=4,
            zero_extra_nfe_score=True,
        ),
        span_scorer=head,
    )
    res = sampler.sample(adapter, batch, meter=meter)
    assert res.realized_nfes == meter.step_nfes == 12
    assert "repair_score" not in meter.by_tag
    assert res.remasked_spans == 2


def test_prism_probe_and_draft_error_probability() -> None:
    adapter = build_tiny_adapter(seed=2, dtype=torch.float32)
    probe = PRISMTokenProbe(hidden_size=adapter.hidden_size, mlp_hidden=16, pooling="max")

    resp = torch.zeros((1, 12), dtype=torch.bool)
    resp[:, 4:] = True
    spans = partition_response_spans(resp, span_len=4)
    batch = MDMBatch(
        input_ids=torch.ones((1, 12), dtype=torch.long),
        attention_mask=torch.ones((1, 12), dtype=torch.bool),
        prompt_mask=~resp,
        response_mask=resp,
    )
    hidden = torch.randn(1, 12, adapter.hidden_size)
    scores = probe.score_spans(adapter, batch, batch.input_ids, hidden, spans)
    assert len(scores) == 1 and scores[0].shape == (2,)
    assert torch.all((scores[0] >= 0.0) & (scores[0] <= 1.0))

    p_nor = draft_error_probability(torch.tensor([0.2, 0.5]), mode="noisy_or")
    assert torch.isclose(p_nor, torch.tensor(1.0 - 0.8 * 0.5))
    p_max = draft_error_probability(torch.tensor([0.2, 0.5]), mode="max")
    assert torch.isclose(p_max, torch.tensor(0.5))
