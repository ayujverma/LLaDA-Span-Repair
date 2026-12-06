"""Shared token selection, confidence scoring, and transfer schedules for MDM samplers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import torch
import torch.nn.functional as F

from ..meter import ForwardMeter
from ..models.contract import MDMAdapter, MDMBatch


@dataclass
class SamplerResult:
    """Standard output container returned by every Stage 1+ sampler."""

    output_ids: torch.Tensor
    last_hidden: torch.Tensor | None
    realized_nfes: int
    draft_nfes: int
    repair_nfes: int
    remasked_tokens: int = 0
    remasked_spans: int = 0
    history: list[dict] = field(default_factory=list)


def mask_forbidden_logits(logits: torch.Tensor, forbidden_ids: Sequence[int]) -> torch.Tensor:
    """Return logits with forbidden token columns set to ``-inf``."""
    if not forbidden_ids:
        return logits
    out = logits.clone()
    for tid in forbidden_ids:
        out[..., tid] = float("-inf")
    return out


def sample_tokens_and_confidence(
    logits: torch.Tensor,
    *,
    temperature: float = 0.0,
    remasking: str = "low_confidence",
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample/argmax tokens from ``[N, V]`` logits and return ``(tokens, confidence)``."""
    if temperature < 0.0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if remasking not in ("low_confidence", "random"):
        raise ValueError(f"remasking must be 'low_confidence' or 'random', got {remasking!r}")

    n_items = int(logits.shape[0])
    if n_items == 0:
        empty_tok = torch.empty((0,), dtype=torch.long, device=logits.device)
        empty_conf = torch.empty((0,), dtype=torch.float32, device=logits.device)
        return empty_tok, empty_conf

    if temperature == 0.0:
        probs = F.softmax(logits.float(), dim=-1)
        tokens = logits.argmax(dim=-1)
    else:
        probs = F.softmax(logits.float() / temperature, dim=-1)
        tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)

    if remasking == "random":
        conf = torch.rand((n_items,), dtype=torch.float32, device=logits.device, generator=generator)
    else:
        conf = probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return tokens, conf


def linear_transfer_counts(n_masked: torch.Tensor, steps: int) -> torch.Tensor:
    """Distribute ``n_masked[b]`` evenly across ``steps`` (summing exactly to ``n_masked[b]``)."""
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}")
    bsz = int(n_masked.shape[0])
    base = n_masked // steps
    rem = n_masked % steps
    counts = base.unsqueeze(1).repeat(1, steps)
    step_idx = torch.arange(steps, device=n_masked.device).unsqueeze(0).expand(bsz, steps)
    counts = counts + (step_idx < rem.unsqueeze(1)).to(counts.dtype)
    return counts


def evaluate_response_token_probs(
    adapter: MDMAdapter,
    batch: MDMBatch,
    current_ids: torch.Tensor,
    *,
    meter: ForwardMeter | None,
    tag: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run 1 metered forward and return ``(token_probs [B, L], hidden [B, L, D])``."""
    hidden = adapter.forward_hidden(
        current_ids,
        attention_mask=batch.attention_mask,
        meter=meter,
        tag=tag,
    )
    bsz, seq_len = current_ids.shape
    token_probs = torch.ones((bsz, seq_len), dtype=torch.float32, device=current_ids.device)
    if batch.response_mask.any():
        logits = adapter.logits_at(hidden, batch.response_mask).float()
        logits = mask_forbidden_logits(logits, adapter.tokens.forbidden_output_ids)
        probs = F.softmax(logits, dim=-1)
        chosen = current_ids[batch.response_mask]
        token_probs[batch.response_mask] = probs.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
    return token_probs, hidden
