"""Detector evaluation metrics: AUROC (with exact tie handling), Hit@1, and clean FP rate."""

from __future__ import annotations

from typing import Sequence


def compute_auroc(scores: Sequence[float], labels: Sequence[float]) -> float | None:
    """Compute ROC AUC using average-rank Mann-Whitney U (handles ties accurately)."""
    if len(scores) != len(labels):
        raise ValueError(f"len(scores)={len(scores)} != len(labels)={len(labels)}")
    pos = [i for i, y in enumerate(labels) if y >= 0.5]
    neg = [i for i, y in enumerate(labels) if y < 0.5]
    n_pos, n_neg = len(pos), len(neg)
    if n_pos == 0 or n_neg == 0:
        return None

    indexed = sorted(enumerate(scores), key=lambda kv: kv[1])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)  # 1-based average rank for ties
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j

    rank_sum_pos = sum(ranks[idx] for idx in pos)
    u_pos = rank_sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u_pos / (n_pos * n_neg))


def compute_span_hit_at_1(
    scores_per_item: Sequence[Sequence[float]],
    labels_per_item: Sequence[Sequence[float]],
) -> float | None:
    """Fraction of faulty drafts where the highest-scoring span is a true faulty span."""
    n_faulty = 0
    n_hits = 0
    for sc, lb in zip(scores_per_item, labels_per_item):
        if not sc or len(sc) != len(lb):
            continue
        if not any(y >= 0.5 for y in lb):
            continue
        n_faulty += 1
        best_idx = max(range(len(sc)), key=lambda idx: sc[idx])
        if lb[best_idx] >= 0.5:
            n_hits += 1
    if n_faulty == 0:
        return None
    return float(n_hits / n_faulty)


def _noisy_or_py(probs: Sequence[float]) -> float:
    prod = 1.0
    for p in probs:
        clamped = min(max(float(p), 0.0), 1.0 - 1e-6)
        prod *= 1.0 - clamped
    return 1.0 - prod


def evaluate_detector_scores(
    scores_per_item: Sequence[Sequence[float]],
    span_labels_per_item: Sequence[Sequence[float] | None],
    draft_error_labels: Sequence[float],
    *,
    clean_threshold: float = 0.5,
) -> dict[str, float | int | None]:
    """Summarize span-level AUROC/Hit@1 and draft-level error AUROC / clean false-positive rate."""
    flat_span_scores: list[float] = []
    flat_span_labels: list[float] = []
    valid_span_scores: list[Sequence[float]] = []
    valid_span_labels: list[Sequence[float]] = []

    draft_max_scores: list[float] = []
    draft_nor_scores: list[float] = []
    clean_total = 0
    clean_fp = 0

    for idx, (sc, sp_lb, dr_lb) in enumerate(zip(scores_per_item, span_labels_per_item, draft_error_labels)):
        max_sc = max(sc) if sc else 0.0
        nor_sc = _noisy_or_py(sc) if sc else 0.0
        draft_max_scores.append(max_sc)
        draft_nor_scores.append(nor_sc)

        if dr_lb < 0.5:
            clean_total += 1
            if max_sc > clean_threshold:
                clean_fp += 1

        if sp_lb is not None and len(sc) == len(sp_lb) and len(sc) > 0:
            flat_span_scores.extend(float(x) for x in sc)
            flat_span_labels.extend(float(y) for y in sp_lb)
            valid_span_scores.append(sc)
            valid_span_labels.append(sp_lb)

    return {
        "n_drafts": len(draft_error_labels),
        "n_span_labeled_drafts": len(valid_span_scores),
        "n_spans_total": len(flat_span_scores),
        "span_auroc": compute_auroc(flat_span_scores, flat_span_labels),
        "span_hit_at_1": compute_span_hit_at_1(valid_span_scores, valid_span_labels),
        "draft_auroc_max": compute_auroc(draft_max_scores, draft_error_labels),
        "draft_auroc_noisy_or": compute_auroc(draft_nor_scores, draft_error_labels),
        "clean_fp_rate_at_0_5": (clean_fp / clean_total) if clean_total > 0 else None,
    }
