"""Tests for detector evaluation metrics (AUROC, Hit@1, clean false-positive rate)."""

from __future__ import annotations

import pytest

from sv_t2m.detector.metrics import compute_auroc, compute_span_hit_at_1, evaluate_detector_scores


def test_compute_auroc_exact_and_ties() -> None:
    assert compute_auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert compute_auroc([0.9, 0.8, 0.2, 0.1], [0, 0, 1, 1]) == pytest.approx(0.0)
    assert compute_auroc([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]) == pytest.approx(0.5)
    assert compute_auroc([0.1, 0.2], [0, 0]) is None


def test_compute_span_hit_at_1_and_summary() -> None:
    scores = [
        [0.1, 0.9, 0.2],  # faulty at idx 1 -> hit
        [0.8, 0.2, 0.3],  # faulty at idx 2 -> miss
        [0.1, 0.2, 0.1],  # clean draft -> ignored for hit@1
    ]
    span_labels = [
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
    ]
    draft_errors = [1.0, 1.0, 0.0]

    assert compute_span_hit_at_1(scores, span_labels) == pytest.approx(0.5)
    summary = evaluate_detector_scores(scores, span_labels, draft_errors)
    assert summary["n_drafts"] == 3
    assert summary["n_span_labeled_drafts"] == 3
    assert summary["span_hit_at_1"] == pytest.approx(0.5)
    assert summary["draft_auroc_max"] == pytest.approx(1.0)
    assert summary["clean_fp_rate_at_0_5"] == pytest.approx(0.0)
