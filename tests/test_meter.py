"""Tests for ForwardMeter NFE accounting and budget enforcement."""

from __future__ import annotations

import pytest

from sv_t2m.meter import BudgetExhaustedError, ForwardMeter


def test_meter_counts_steps_examples_and_tags() -> None:
    meter = ForwardMeter(budget=5, record_events=True)
    assert meter.remaining == 5
    assert meter.can_afford(5)
    assert not meter.can_afford(6)

    with meter.scope("draft"):
        meter.record(batch_size=2, seq_len=64)
        meter.record(batch_size=2, seq_len=64)

    meter.record(batch_size=4, seq_len=32, tag="repair", nfe=1)

    assert meter.step_nfes == 3
    assert meter.remaining == 2
    assert meter.example_nfes == 2 + 2 + 4
    assert meter.tokens_processed == 2 * 64 * 2 + 4 * 32
    assert meter.by_tag["draft"].step_nfes == 2
    assert meter.by_tag["repair"].step_nfes == 1
    assert len(meter.events) == 3


def test_meter_budget_exhaustion_is_atomic() -> None:
    meter = ForwardMeter(budget=2)
    meter.record(batch_size=1, seq_len=16, tag="draft")
    meter.record(batch_size=1, seq_len=16, tag="draft")

    with pytest.raises(BudgetExhaustedError):
        meter.record(batch_size=1, seq_len=16, tag="repair")

    # Failed call must not mutate realized counts.
    assert meter.step_nfes == 2
    assert meter.remaining == 0
    assert "repair" not in meter.by_tag


def test_meter_zero_nfe_and_reset() -> None:
    meter = ForwardMeter(budget=1)
    meter.record(batch_size=2, seq_len=16, tag="detector", nfe=0)
    assert meter.step_nfes == 0
    assert meter.remaining == 1

    meter.record(batch_size=2, seq_len=16, tag="draft", nfe=1)
    assert meter.step_nfes == 1
    meter.reset()
    assert meter.step_nfes == 0
    assert meter.by_tag == {}
    assert meter.remaining == 1
