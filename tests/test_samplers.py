"""Tests for Ordinary, ReMDM-conf/T2M, and Span-T2M samplers on TinyMDM."""

from __future__ import annotations

import torch

from sv_t2m.meter import ForwardMeter
from sv_t2m.models.contract import MDMBatch
from sv_t2m.models.tiny_mdm import build_tiny_adapter
from sv_t2m.sampling import (
    OrdinaryConfig,
    OrdinarySampler,
    ReMDMConfSampler,
    ReMDMConfig,
    SpanT2MConfig,
    SpanT2MSampler,
    partition_response_spans,
)


def _make_batch(mask_id: int, pad_id: int) -> MDMBatch:
    # Row 0: prompt [0..3], response [4..19] (16 tokens), no pad
    # Row 1: prompt [0..5], response [6..17] (12 tokens), pad [18..19]
    bsz, seq_len = 2, 20
    input_ids = torch.full((bsz, seq_len), mask_id, dtype=torch.long)
    attn = torch.ones((bsz, seq_len), dtype=torch.bool)
    prompt = torch.zeros((bsz, seq_len), dtype=torch.bool)
    resp = torch.zeros((bsz, seq_len), dtype=torch.bool)

    prompt[0, :4] = True
    input_ids[0, :4] = torch.tensor([10, 11, 12, 13])
    resp[0, 4:] = True

    prompt[1, :6] = True
    input_ids[1, :6] = torch.tensor([20, 21, 22, 23, 24, 25])
    resp[1, 6:18] = True
    attn[1, 18:] = False
    input_ids[1, 18:] = pad_id

    return MDMBatch(input_ids=input_ids, attention_mask=attn, prompt_mask=prompt, response_mask=resp)


def _assert_valid_completion(batch: MDMBatch, output_ids: torch.Tensor, mask_id: int, forbidden: tuple[int, ...]) -> None:
    assert output_ids.shape == batch.input_ids.shape
    # Prompt and pad tokens must remain byte-for-byte identical.
    assert torch.equal(output_ids[batch.prompt_mask], batch.input_ids[batch.prompt_mask])
    assert torch.equal(output_ids[~batch.attention_mask], batch.input_ids[~batch.attention_mask])
    # No masks or forbidden tokens in editable response positions.
    resp_vals = output_ids[batch.response_mask]
    assert not (resp_vals == mask_id).any()
    for tid in forbidden:
        assert not (resp_vals == tid).any()


def test_partition_response_spans_respects_prompt_and_pad() -> None:
    adapter = build_tiny_adapter(seed=0)
    batch = _make_batch(adapter.tokens.mask_token_id, adapter.tokens.pad_token_id)
    spans = partition_response_spans(batch.response_mask, span_len=6)
    assert [(s.start, s.end) for s in spans[0]] == [(4, 10), (10, 16), (16, 20)]
    assert [(s.start, s.end) for s in spans[1]] == [(6, 12), (12, 18)]


def test_ordinary_sampler_full_and_blockwise_preserve_invariants() -> None:
    adapter = build_tiny_adapter(seed=1, dtype=torch.float32)
    adapter.model.eval()  # type: ignore[attr-defined]
    batch = _make_batch(adapter.tokens.mask_token_id, adapter.tokens.pad_token_id)

    for block_len in (None, 6):
        meter = ForwardMeter(budget=8)
        sampler = OrdinarySampler(OrdinaryConfig(steps=8, temperature=0.0, block_length=block_len, record_history=True))
        res = sampler.sample(adapter, batch, meter=meter)
        assert res.realized_nfes == meter.step_nfes <= 8
        assert res.last_hidden is not None
        _assert_valid_completion(batch, res.output_ids, adapter.tokens.mask_token_id, adapter.tokens.forbidden_output_ids)


def test_ordinary_sampler_seeded_stochastic_is_reproducible() -> None:
    adapter = build_tiny_adapter(seed=2, dtype=torch.float32)
    adapter.model.eval()  # type: ignore[attr-defined]
    batch = _make_batch(adapter.tokens.mask_token_id, adapter.tokens.pad_token_id)
    sampler = OrdinarySampler(OrdinaryConfig(steps=6, temperature=0.8, remasking="random"))

    r1 = sampler.sample(adapter, batch, generator=torch.Generator().manual_seed(123))
    r2 = sampler.sample(adapter, batch, generator=torch.Generator().manual_seed(123))
    assert torch.equal(r1.output_ids, r2.output_ids)


def test_remdm_conf_sampler_respects_budget_and_threshold() -> None:
    adapter = build_tiny_adapter(seed=3, dtype=torch.float32)
    adapter.model.eval()  # type: ignore[attr-defined]
    batch = _make_batch(adapter.tokens.mask_token_id, adapter.tokens.pad_token_id)

    # Always remask lowest-confidence 3 tokens with budget 16.
    meter = ForwardMeter(budget=16)
    sampler = ReMDMConfSampler(
        ReMDMConfig(total_budget=16, draft_nfes=8, remask_k=3, regen_steps_per_round=1, record_history=True)
    )
    res = sampler.sample(adapter, batch, meter=meter)
    assert res.realized_nfes == meter.step_nfes == 16
    assert res.draft_nfes == 8 and res.repair_nfes == 8
    assert res.remasked_tokens > 0
    assert res.remasked_spans == 0
    _assert_valid_completion(batch, res.output_ids, adapter.tokens.mask_token_id, adapter.tokens.forbidden_output_ids)

    # Impossible threshold -> zero tokens wiped, stops cleanly.
    meter_early = ForwardMeter(budget=16)
    sampler_early = ReMDMConfSampler(
        ReMDMConfig(total_budget=16, draft_nfes=8, remask_k=3, conf_threshold=-1.0)
    )
    res_early = sampler_early.sample(adapter, batch, meter=meter_early)
    assert res_early.remasked_tokens == 0
    assert res_early.repair_nfes == 1
    assert meter_early.step_nfes == 9


def test_span_t2m_wipes_whole_flagged_block_with_zero_extra_score_nfes() -> None:
    adapter = build_tiny_adapter(seed=4, dtype=torch.float32)
    adapter.model.eval()  # type: ignore[attr-defined]
    batch = _make_batch(adapter.tokens.mask_token_id, adapter.tokens.pad_token_id)
    mask_id = adapter.tokens.mask_token_id

    # Spy on forward_hidden inputs during repair_regen to confirm whole span 1 was wiped to [MASK].
    seen_repair_inputs: list[torch.Tensor] = []
    orig_forward_hidden = adapter.forward_hidden

    def spy_forward_hidden(input_ids, attention_mask=None, *, meter=None, tag="forward"):
        if tag == "repair_regen":
            seen_repair_inputs.append(input_ids.clone())
        return orig_forward_hidden(input_ids, attention_mask=attention_mask, meter=meter, tag=tag)

    class _PickSpanOneScorer:
        def score_spans(self, adapter, batch, current_ids, hidden_states, spans_per_row):
            out = []
            for row_spans in spans_per_row:
                s = torch.zeros((len(row_spans),), dtype=torch.float32)
                if len(row_spans) > 1:
                    s[1] = 10.0  # force selection of span index 1
                out.append(s)
            return out

    adapter.forward_hidden = spy_forward_hidden  # type: ignore[method-assign]
    try:
        meter = ForwardMeter(budget=16, record_events=True)
        sampler = SpanT2MSampler(
            SpanT2MConfig(
                total_budget=16,
                draft_nfes=12,
                span_len=4,
                top_k_spans=1,
                threshold=0.5,
                regen_steps_per_round=4,
                zero_extra_nfe_score=True,
                record_history=True,
            ),
            span_scorer=_PickSpanOneScorer(),
        )
        res = sampler.sample(adapter, batch, meter=meter)
    finally:
        adapter.forward_hidden = orig_forward_hidden  # type: ignore[method-assign]

    assert res.realized_nfes == meter.step_nfes == 16
    assert res.draft_nfes == 12
    assert res.repair_nfes == 4  # zero NFEs spent on scoring!
    assert "repair_score" not in meter.by_tag
    assert res.remasked_spans == 2  # 1 span per row
    assert res.remasked_tokens == 8  # two spans of length 4

    # First repair_regen forward must see ALL 4 tokens of span 1 wiped to [MASK]:
    # Row 0 span 1 is [8:12], Row 1 span 1 is [10:14].
    first_regen_in = seen_repair_inputs[0]
    assert torch.all(first_regen_in[0, 8:12] == mask_id)
    assert torch.all(first_regen_in[0, 4:8] != mask_id)
    assert torch.all(first_regen_in[1, 10:14] == mask_id)
    assert torch.all(first_regen_in[1, 6:10] != mask_id)
    _assert_valid_completion(batch, res.output_ids, mask_id, adapter.tokens.forbidden_output_ids)


def test_span_t2m_threshold_skips_clean_draft_with_zero_damage() -> None:
    adapter = build_tiny_adapter(seed=5, dtype=torch.float32)
    adapter.model.eval()  # type: ignore[attr-defined]
    batch = _make_batch(adapter.tokens.mask_token_id, adapter.tokens.pad_token_id)

    class _ZeroRiskScorer:
        def score_spans(self, adapter, batch, current_ids, hidden_states, spans_per_row):
            return [torch.zeros((len(r),), dtype=torch.float32) for r in spans_per_row]

    meter = ForwardMeter(budget=16)
    sampler = SpanT2MSampler(
        SpanT2MConfig(total_budget=16, draft_nfes=12, span_len=4, threshold=0.5, zero_extra_nfe_score=True),
        span_scorer=_ZeroRiskScorer(),
    )
    res = sampler.sample(adapter, batch, meter=meter)
    assert res.remasked_spans == 0
    assert res.remasked_tokens == 0
    assert res.repair_nfes == 0
    assert res.realized_nfes == meter.step_nfes == 12


def test_nfe_matched_samplers_all_fit_within_identical_budget() -> None:
    adapter = build_tiny_adapter(seed=6, dtype=torch.float32)
    adapter.model.eval()  # type: ignore[attr-defined]
    batch = _make_batch(adapter.tokens.mask_token_id, adapter.tokens.pad_token_id)

    budget = 16
    results = {}
    for name, sampler in (
        ("ordinary", OrdinarySampler(OrdinaryConfig(steps=budget))),
        ("remdm_conf", ReMDMConfSampler(ReMDMConfig(total_budget=budget, draft_nfes=10, remask_k=3))),
        ("span_t2m", SpanT2MSampler(SpanT2MConfig(total_budget=budget, draft_nfes=12, span_len=4))),
    ):
        meter = ForwardMeter(budget=budget)
        res = sampler.sample(adapter, batch, meter=meter)
        assert res.realized_nfes == meter.step_nfes <= budget
        _assert_valid_completion(batch, res.output_ids, adapter.tokens.mask_token_id, adapter.tokens.forbidden_output_ids)
        results[name] = res

    assert results["ordinary"].realized_nfes == budget
    assert results["remdm_conf"].realized_nfes == budget
    assert results["span_t2m"].realized_nfes == budget
