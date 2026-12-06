"""Zero-extra-NFE Span Detector Head (g_m) and PRISM token-probe baseline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.contract import MDMAdapter, MDMBatch
from ..sampling.spans import Span


@dataclass(frozen=True)
class SpanDetectorConfig:
    hidden_size: int
    mlp_hidden: int = 128
    pooling: str = "mil"  # "mil" (token proj + attn/max/mean), "mean", or "mean_max"
    dropout: float = 0.2

    def __post_init__(self) -> None:
        if self.hidden_size <= 0 or self.mlp_hidden <= 0:
            raise ValueError("hidden_size and mlp_hidden must be positive")
        if self.pooling not in ("mil", "mean", "mean_max"):
            raise ValueError(f"pooling must be 'mil', 'mean', or 'mean_max', got {self.pooling!r}")

    @property
    def input_dim(self) -> int:
        return self.hidden_size * 2 if self.pooling == "mean_max" else self.hidden_size


class SpanDetectorHead(nn.Module):
    """Lightweight MLP head pooling hidden states over each span B_m to predict P(error in B_m).

    - ``pooling="mil"``: projects each token into ``mlp_hidden`` first, then aggregates with
      gated attention + max + mean pooling over the span (sensitive to both 1-token
      syntax/operator bugs and multi-token reasoning drift, with 4x fewer params than ``mean_max``).
    - ``pooling="mean"`` / ``"mean_max"``: pools raw hidden states first, then applies MLP.

    Implements ``SpanScorer`` so ``SpanT2MSampler`` runs it on cached hidden states at 0 extra NFEs.
    """

    def __init__(self, config: SpanDetectorConfig) -> None:
        super().__init__()
        self.config = config
        if config.pooling == "mil":
            self.token_proj = nn.Sequential(
                nn.LayerNorm(config.hidden_size),
                nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity(),
                nn.Linear(config.hidden_size, config.mlp_hidden),
                nn.GELU(),
            )
            self.attn_gate = nn.Linear(config.mlp_hidden, 1)
            self.span_out = nn.Sequential(
                nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity(),
                nn.Linear(config.mlp_hidden * 2, 1),
            )
        else:
            layers: list[nn.Module] = [
                nn.LayerNorm(config.input_dim),
                nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity(),
                nn.Linear(config.input_dim, config.mlp_hidden),
                nn.GELU(),
            ]
            if config.dropout > 0.0:
                layers.append(nn.Dropout(config.dropout))
            layers.append(nn.Linear(config.mlp_hidden, 1))
            self.net = nn.Sequential(*layers)

    @property
    def compute_dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    def _pool_mil_slices(self, slices: Sequence[torch.Tensor]) -> torch.Tensor:
        """Encode variable-length token slices ``[L_m, D]`` and produce span logits ``[N_spans]``."""
        target_dtype = self.compute_dtype
        if not slices:
            return next(self.parameters()).new_empty((0,), dtype=target_dtype)

        lengths = [int(s.shape[0]) for s in slices]
        flat_tok = torch.cat([s.to(target_dtype) for s in slices], dim=0)
        flat_u = self.token_proj(flat_tok)
        flat_att = self.attn_gate(flat_u).squeeze(-1)

        span_vecs: list[torch.Tensor] = []
        offset = 0
        for length in lengths:
            u = flat_u[offset : offset + length]
            att = flat_att[offset : offset + length]
            offset += length
            w = F.softmax(att, dim=0).unsqueeze(-1)
            z_attn = (w * u).sum(dim=0)
            z_max = u.max(dim=0).values
            span_vecs.append(torch.cat((z_attn, z_max), dim=-1))

        return self.span_out(torch.stack(span_vecs, dim=0)).squeeze(-1)

    def pool_spans(
        self,
        hidden_states: torch.Tensor,
        spans_per_row: Sequence[Sequence[Span]],
    ) -> tuple[torch.Tensor, list[int]]:
        """Pool ``hidden_states [B, L, D]`` for ``mean`` / ``mean_max`` modes."""
        target_dtype = self.compute_dtype
        pooled: list[torch.Tensor] = []
        counts: list[int] = []
        for b, row_spans in enumerate(spans_per_row):
            counts.append(len(row_spans))
            for sp in row_spans:
                sl = hidden_states[b, sp.start : sp.end, :].to(target_dtype)
                mean_vec = sl.mean(dim=0)
                if self.config.pooling == "mean_max":
                    max_vec = sl.max(dim=0).values
                    pooled.append(torch.cat((mean_vec, max_vec), dim=-1))
                else:
                    pooled.append(mean_vec)

        if not pooled:
            empty = hidden_states.new_empty((0, self.config.input_dim), dtype=target_dtype)
            return empty, counts
        return torch.stack(pooled, dim=0), counts

    def forward_pooled_logits(self, pooled_features: torch.Tensor) -> torch.Tensor:
        """Score pre-pooled span features ``[N_spans, D_pool] -> [N_spans]`` logits (non-MIL)."""
        if self.config.pooling == "mil":
            raise RuntimeError("forward_pooled_logits is for 'mean'/'mean_max'; use forward_span_slices for 'mil'")
        target_dtype = self.compute_dtype
        if pooled_features.shape[0] == 0:
            return pooled_features.new_empty((0,), dtype=target_dtype)
        return self.net(pooled_features.to(target_dtype)).squeeze(-1)

    def forward_span_slices(self, slices: Sequence[torch.Tensor], counts: Sequence[int]) -> list[torch.Tensor]:
        """Compute per-row span logits from raw token slices ``[L_m, D]`` (works for all pooling modes)."""
        if self.config.pooling == "mil":
            flat_logits = self._pool_mil_slices(slices)
        else:
            target_dtype = self.compute_dtype
            if not slices:
                flat_logits = next(self.parameters()).new_empty((0,), dtype=target_dtype)
            else:
                pooled = []
                for sl in slices:
                    sl_t = sl.to(target_dtype)
                    mean_v = sl_t.mean(dim=0)
                    if self.config.pooling == "mean_max":
                        pooled.append(torch.cat((mean_v, sl_t.max(dim=0).values), dim=-1))
                    else:
                        pooled.append(mean_v)
                flat_logits = self.net(torch.stack(pooled, dim=0)).squeeze(-1)

        out: list[torch.Tensor] = []
        offset = 0
        for c in counts:
            out.append(flat_logits[offset : offset + c])
            offset += c
        return out

    def forward_logits(
        self,
        hidden_states: torch.Tensor,
        spans_per_row: Sequence[Sequence[Span]],
    ) -> list[torch.Tensor]:
        """Return one 1D tensor of span logits ``s_m`` per batch row."""
        if self.config.pooling == "mil":
            slices: list[torch.Tensor] = []
            counts: list[int] = []
            for b, row_spans in enumerate(spans_per_row):
                counts.append(len(row_spans))
                for sp in row_spans:
                    slices.append(hidden_states[b, sp.start : sp.end, :])
            return self.forward_span_slices(slices, counts)

        pooled, counts = self.pool_spans(hidden_states, spans_per_row)
        flat_logits = self.forward_pooled_logits(pooled)
        out: list[torch.Tensor] = []
        offset = 0
        for c in counts:
            out.append(flat_logits[offset : offset + c])
            offset += c
        return out

    @torch.no_grad()
    def score_spans(
        self,
        adapter: MDMAdapter,
        batch: MDMBatch,
        current_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        spans_per_row: Sequence[Sequence[Span]],
    ) -> list[torch.Tensor]:
        """SpanScorer protocol: returns g_m = sigmoid(s_m) in [0, 1] with zero extra NFEs."""
        logits_per_row = self.forward_logits(hidden_states, spans_per_row)
        return [torch.sigmoid(s) for s in logits_per_row]


def span_bce_loss(
    logits_per_row: Sequence[torch.Tensor],
    labels_per_row: Sequence[torch.Tensor],
) -> torch.Tensor:
    """Unbiased pooled BCE on g_m (dL_det/ds_m = g_m - e_m; zero lm_head gradient)."""
    flat_logits = (
        torch.cat([t for t in logits_per_row if t.numel() > 0], dim=0)
        if any(t.numel() > 0 for t in logits_per_row)
        else None
    )
    if flat_logits is None:
        ref = logits_per_row[0] if logits_per_row else torch.zeros(())
        return ref.sum() * 0.0
    flat_labels = torch.cat(
        [t.to(device=flat_logits.device, dtype=flat_logits.dtype) for t in labels_per_row if t.numel() > 0],
        dim=0,
    )
    return F.binary_cross_entropy_with_logits(flat_logits, flat_labels, reduction="mean")


def draft_error_probability(span_probs: torch.Tensor, mode: str = "noisy_or") -> torch.Tensor:
    """Aggregate per-span probabilities ``g_m`` into draft-level error probability."""
    if span_probs.numel() == 0:
        return span_probs.new_zeros(())
    if mode == "max":
        return span_probs.max()
    if mode == "noisy_or":
        clamped = span_probs.clamp(0.0, 1.0 - 1e-6)
        return 1.0 - torch.prod(1.0 - clamped)
    raise ValueError(f"Unsupported aggregation mode: {mode!r}")


class PRISMTokenProbe(nn.Module):
    """PRISM-style token-level hidden-state error probe baseline (pooled to spans at inference)."""

    def __init__(self, hidden_size: int, mlp_hidden: int = 128, pooling: str = "max") -> None:
        super().__init__()
        if pooling not in ("max", "mean"):
            raise ValueError(f"pooling must be 'max' or 'mean', got {pooling!r}")
        self.hidden_size = hidden_size
        self.pooling = pooling
        self.net = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, 1),
        )

    def forward_token_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Predict per-token error logits ``[..., L]`` from ``[..., D]`` hidden states."""
        target_dtype = next(self.parameters()).dtype
        return self.net(hidden_states.to(target_dtype)).squeeze(-1)

    @torch.no_grad()
    def score_spans(
        self,
        adapter: MDMAdapter,
        batch: MDMBatch,
        current_ids: torch.Tensor,
        hidden_states: torch.Tensor,
        spans_per_row: Sequence[Sequence[Span]],
    ) -> list[torch.Tensor]:
        tok_probs = torch.sigmoid(self.forward_token_logits(hidden_states))
        scores: list[torch.Tensor] = []
        for b, row_spans in enumerate(spans_per_row):
            if not row_spans:
                scores.append(hidden_states.new_empty((0,), dtype=torch.float32))
                continue
            row_scores = []
            for sp in row_spans:
                sl = tok_probs[b, sp.start : sp.end]
                row_scores.append(sl.max() if self.pooling == "max" else sl.mean())
            scores.append(torch.stack(row_scores))
        return scores


def load_span_detector(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> SpanDetectorHead:
    """Load a saved ``SpanDetectorHead`` checkpoint from Stage 3 or Stage 4."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    head = SpanDetectorHead(SpanDetectorConfig(**payload["config"]))
    head.load_state_dict(payload["state_dict"])
    return head.to(device=device, dtype=dtype).eval()


def load_prism_probe(
    path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    pooling: str = "max",
) -> PRISMTokenProbe:
    """Load a saved ``PRISMTokenProbe`` checkpoint from Stage 3."""
    payload = torch.load(Path(path), map_location=device, weights_only=True)
    probe = PRISMTokenProbe(
        hidden_size=int(payload["hidden_size"]),
        mlp_hidden=int(payload.get("mlp_hidden", 128)),
        pooling=pooling,
    )
    probe.load_state_dict(payload["state_dict"])
    return probe.to(device=device, dtype=dtype).eval()
