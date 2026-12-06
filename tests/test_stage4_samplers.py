"""Tests for Stage 4 samplers (PRISM, DiVR, SV-T2M threshold gating) and checkpoint loading."""

from __future__ import annotations

import inspect
from pathlib import Path

import torch

from sv_t2m.data import BenchmarkExample
from sv_t2m.detector import (
    PRISMTokenProbe,
    SpanDetectorConfig,
    SpanDetectorHead,
    load_prism_probe,
    load_span_detector,
)
from sv_t2m.eval import EvalConfig, evaluate_benchmark
from sv_t2m.meter import ForwardMeter
from sv_t2m.models.llada import build_llada_adapter
from sv_t2m.models.tiny_mdm import build_tiny_adapter
from sv_t2m.sampling import (
    DiVRConfig,
    DiVRSearchSampler,
    PRISMConfig,
    PRISMTokenRemaskSampler,
    SpanT2MConfig,
    SpanT2MSampler,
)


class _ConstantSpanScorer:
    """Deterministic scorer stub returning fixed span scores to test threshold gating."""

    def __init__(self, score_value: float) -> None:
        self.score_value = score_value

    def score_spans(self, adapter, batch, current_ids, hidden_states, spans_per_row):
        return [
            torch.full((len(row),), self.score_value, dtype=torch.float32, device=hidden_states.device)
            for row in spans_per_row
        ]


class _CharTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 1000 for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(i % 128 for i in ids).decode("ascii", errors="replace")


def test_prism_and_divr_respect_forward_meter_budget() -> None:
    adapter = build_tiny_adapter(seed=0)
    probe = PRISMTokenProbe(hidden_size=adapter.hidden_size, mlp_hidden=16, pooling="max")
    span_head = SpanDetectorHead(SpanDetectorConfig(hidden_size=adapter.hidden_size, mlp_hidden=16, pooling="mil"))

    # Minimal batch: 2 rows of len 24 (8 prompt, 16 masked response)
    from sv_t2m.models.contract import MDMBatch

    bsz, p_len, r_len = 2, 8, 16
    ids = torch.full((bsz, p_len + r_len), adapter.tokens.mask_token_id, dtype=torch.long)
    ids[:, :p_len] = 5
    attn = torch.ones_like(ids, dtype=torch.bool)
    p_mask = torch.zeros_like(attn)
    p_mask[:, :p_len] = True
    r_mask = ~p_mask
    batch = MDMBatch(input_ids=ids, attention_mask=attn, prompt_mask=p_mask, response_mask=r_mask)

    prism = PRISMTokenRemaskSampler(
        PRISMConfig(total_budget=12, draft_nfes=8, remask_k=4, threshold=0.0, regen_steps_per_round=4),
        token_probe=probe,
    )
    m_prism = ForwardMeter(budget=12)
    res_p = prism.sample(adapter, batch, meter=m_prism)
    assert res_p.realized_nfes <= 12
    assert m_prism.step_nfes == res_p.realized_nfes
    assert res_p.remasked_tokens > 0
    assert (res_p.output_ids[r_mask] != adapter.tokens.mask_token_id).all()

    divr = DiVRSearchSampler(
        DiVRConfig(
            total_budget=12,
            draft_nfes=6,
            span_len=8,
            top_k_spans=1,
            threshold=0.0,
            num_candidates=2,
            candidate_regen_steps=2,
        ),
        verifier=span_head,
    )
    m_divr = ForwardMeter(budget=12)
    res_d = divr.sample(adapter, batch, meter=m_divr)
    assert res_d.realized_nfes <= 12
    assert m_divr.step_nfes == res_d.realized_nfes
    assert res_d.remasked_spans >= 2
    assert (res_d.output_ids[r_mask] != adapter.tokens.mask_token_id).all()


def test_sv_t2m_threshold_gating_saves_nfes_on_clean_drafts() -> None:
    adapter = build_tiny_adapter(seed=1)
    from sv_t2m.models.contract import MDMBatch

    bsz, p_len, r_len = 2, 8, 16
    ids = torch.full((bsz, p_len + r_len), adapter.tokens.mask_token_id, dtype=torch.long)
    ids[:, :p_len] = 7
    attn = torch.ones_like(ids, dtype=torch.bool)
    p_mask = torch.zeros_like(attn)
    p_mask[:, :p_len] = True
    r_mask = ~p_mask
    batch = MDMBatch(input_ids=ids, attention_mask=attn, prompt_mask=p_mask, response_mask=r_mask)

    clean_sampler = SpanT2MSampler(
        SpanT2MConfig(total_budget=12, draft_nfes=8, span_len=8, top_k_spans=1, threshold=0.5, max_rounds=1),
        span_scorer=_ConstantSpanScorer(0.1),
    )
    res_clean = clean_sampler.sample(adapter, batch, meter=ForwardMeter(budget=12))
    assert res_clean.realized_nfes == 8
    assert res_clean.repair_nfes == 0
    assert res_clean.remasked_tokens == 0

    faulty_sampler = SpanT2MSampler(
        SpanT2MConfig(
            total_budget=12,
            draft_nfes=8,
            span_len=8,
            top_k_spans=1,
            threshold=0.5,
            regen_steps_per_round=4,
            max_rounds=1,
        ),
        span_scorer=_ConstantSpanScorer(0.9),
    )
    res_faulty = faulty_sampler.sample(adapter, batch, meter=ForwardMeter(budget=12))
    assert 8 < res_faulty.realized_nfes <= 12
    assert res_faulty.remasked_spans == 2
    assert res_faulty.remasked_tokens == 16  # whole span wiped


def test_checkpoint_loaders_and_evaluate_benchmark_stage4_methods(tmp_path: Path) -> None:
    adapter = build_tiny_adapter(seed=0)
    tok = _CharTok()

    head = SpanDetectorHead(SpanDetectorConfig(hidden_size=adapter.hidden_size, mlp_hidden=16, pooling="mil"))
    head_path = tmp_path / "span_detector.pt"
    torch.save({"config": head.config.__dict__, "state_dict": head.state_dict()}, head_path)
    loaded_head = load_span_detector(head_path)
    assert loaded_head.config == head.config

    probe = PRISMTokenProbe(hidden_size=adapter.hidden_size, mlp_hidden=16, pooling="max")
    probe_path = tmp_path / "prism_probe.pt"
    torch.save({"hidden_size": adapter.hidden_size, "mlp_hidden": 16, "state_dict": probe.state_dict()}, probe_path)
    loaded_probe = load_prism_probe(probe_path)
    assert loaded_probe.hidden_size == adapter.hidden_size

    examples = [
        BenchmarkExample(
            example_id="cd/0",
            task="countdown",
            split="test",
            prompt="Numbers [2, 3, 4], target 10",
            reference_solution="2 * 3 + 4",
            metadata={"numbers": [2, 3, 4], "target": 10},
        )
    ]
    cfg = EvalConfig(batch_size=1, max_prompt_tokens=32, max_new_tokens=16, span_len=8, block_length=8, remask_k=2)
    for method in ("sv_t2m", "cdlm", "scope", "prism_frozen", "divr"):
        summary = evaluate_benchmark(
            adapter,
            tok,
            examples,
            sampler_name=method,
            budget=8,
            config=cfg,
            span_scorer=loaded_head,
            prism_probe=loaded_probe,
        )
        assert summary["sampler"] == method
        assert summary["mean_realized_nfes"] <= 8.0

    sig = inspect.signature(build_llada_adapter)
    assert "lora_adapter_dir" in sig.parameters
