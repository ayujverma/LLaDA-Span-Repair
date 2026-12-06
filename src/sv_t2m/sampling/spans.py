"""Span partitioning and zero-extra-NFE span scoring interfaces for Span-T2M."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence, runtime_checkable

import torch
import torch.nn.functional as F

from ..models.contract import MDMAdapter, MDMBatch


@dataclass(frozen=True)
class Span:
    """Contiguous half-open token interval ``[start, end)`` within one row's response."""

    batch_idx: int
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


def partition_response_spans(response_mask: torch.Tensor, span_len: int) -> list[list[Span]]:
    """Partition each batch row's editable ``response_mask`` into contiguous spans of <= ``span_len``."""
    if response_mask.ndim != 2 or response_mask.dtype != torch.bool:
        raise ValueError(f"response_mask must be 2D bool, got {tuple(response_mask.shape)} {response_mask.dtype}")
    if span_len <= 0:
        raise ValueError(f"span_len must be positive, got {span_len}")

    bsz, seq_len = int(response_mask.shape[0]), int(response_mask.shape[1])
    spans_per_row: list[list[Span]] = []
    mask_cpu = response_mask.detach().cpu()

    for b in range(bsz):
        row_spans: list[Span] = []
        row = mask_cpu[b]
        i = 0
        while i < seq_len:
            if not bool(row[i].item()):
                i += 1
                continue
            seg_start = i
            while i < seq_len and bool(row[i].item()):
                i += 1
            seg_end = i
            for pos in range(seg_start, seg_end, span_len):
                row_spans.append(Span(batch_idx=b, start=pos, end=min(pos + span_len, seg_end)))
        spans_per_row.append(row_spans)
    return spans_per_row


def build_span_wipe_mask(
    spans_per_row: Sequence[Sequence[Span]],
    selected_indices: Sequence[Sequence[int]],
    shape: tuple[int, int],
    device: torch.device,
) -> torch.Tensor:
    """Build ``[B, L]`` boolean mask wiping ALL positions of each selected span."""
    wipe = torch.zeros(shape, dtype=torch.bool, device=device)
    for b, indices in enumerate(selected_indices):
        row_spans = spans_per_row[b]
        for idx in indices:
            sp = row_spans[idx]
            wipe[b, sp.start : sp.end] = True
    return wipe


@runtime_checkable
class SpanScorer(Protocol):
    """Scores each span ``B_m`` using cached hidden states (0 extra NFEs)."""

    def score_spans(
        self,
        adapter: MDMAdapter,
        batch: MDMBatch,
        current_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        spans_per_row: Sequence[Sequence[Span]],
    ) -> list[torch.Tensor]:
        """Return one 1D risk tensor ``[M_b]`` per batch row (higher = more likely faulty)."""


@dataclass(frozen=True)
class TokenConfidenceSpanScorer:
    """Stage 1 heuristic span scorer pooling ``1 - p(token)`` from cached hidden states."""

    pooling: str = "mean"  # "mean" or "max"

    def __post_init__(self) -> None:
        if self.pooling not in ("mean", "max"):
            raise ValueError(f"pooling must be 'mean' or 'max', got {self.pooling!r}")

    def score_spans(
        self,
        adapter: MDMAdapter,
        batch: MDMBatch,
        current_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        spans_per_row: Sequence[Sequence[Span]],
    ) -> list[torch.Tensor]:
        bsz, seq_len = current_ids.shape
        device = current_ids.device

        # Compute 1 - p(y_i | hidden) ONLY on editable response positions (no [B, L, V] materialization).
        token_risk = torch.zeros((bsz, seq_len), dtype=torch.float32, device=device)
        if batch.response_mask.any():
            logits = adapter.logits_at(hidden_states, batch.response_mask).float()
            for tid in adapter.tokens.forbidden_output_ids:
                logits[:, tid] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            toks = current_ids[batch.response_mask]
            # If a token happened to be masked/forbidden, assign max risk 1.0.
            chosen_p = probs.gather(-1, toks.unsqueeze(-1)).squeeze(-1)
            is_mask = toks == adapter.tokens.mask_token_id
            risk_vals = torch.where(is_mask, torch.ones_like(chosen_p), 1.0 - chosen_p)
            token_risk[batch.response_mask] = risk_vals

        scores: list[torch.Tensor] = []
        for b, row_spans in enumerate(spans_per_row):
            if not row_spans:
                scores.append(torch.empty((0,), dtype=torch.float32, device=device))
                continue
            row_scores = []
            for sp in row_spans:
                sl = token_risk[b, sp.start : sp.end]
                row_scores.append(sl.max() if self.pooling == "max" else sl.mean())
            scores.append(torch.stack(row_scores))
        return scores
