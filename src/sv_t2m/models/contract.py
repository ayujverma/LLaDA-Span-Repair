"""Unshifted bidirectional MDM contract shared by LLaDA-8B and the tiny test MDM.

Key invariants enforced here:
1. Unshifted alignment: hidden state / logit at position ``i`` predicts token ``i``.
2. Copy-over semantics: prompt tokens, padding, and unmasked response tokens are
   never overwritten unless explicitly remasked.
3. Sliced ``lm_head`` projection: training and loss computation project ONLY
   selected positions (never materializing ``[B, L, V]`` logits during training).
4. Strict NFE metering: every backbone forward pass registers 1 NFE on ``ForwardMeter``
   when a meter is provided.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as F

from ..meter import ForwardMeter


@dataclass(frozen=True)
class TokenSpec:
    """Special token IDs and vocabulary bounds for an MDM backbone."""

    mask_token_id: int
    pad_token_id: int
    eos_token_id: int
    vocab_size: int
    forbidden_output_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        for name, tid in (
            ("mask_token_id", self.mask_token_id),
            ("pad_token_id", self.pad_token_id),
            ("eos_token_id", self.eos_token_id),
        ):
            if not (0 <= tid < self.vocab_size):
                raise ValueError(f"{name}={tid} out of range [0, {self.vocab_size})")
        for tid in self.forbidden_output_ids:
            if not (0 <= tid < self.vocab_size):
                raise ValueError(f"forbidden_output_id={tid} out of range [0, {self.vocab_size})")


@dataclass(frozen=True)
class MDMBatch:
    """Validated batch of prompt + response sequences for an unshifted MDM."""

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    prompt_mask: torch.Tensor
    response_mask: torch.Tensor
    targets: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [B, L], got {tuple(self.input_ids.shape)}")
        shape = self.input_ids.shape
        for name, tensor in (
            ("attention_mask", self.attention_mask),
            ("prompt_mask", self.prompt_mask),
            ("response_mask", self.response_mask),
        ):
            if tensor.shape != shape:
                raise ValueError(f"{name} shape {tuple(tensor.shape)} != input_ids shape {tuple(shape)}")
            if tensor.dtype != torch.bool:
                raise ValueError(f"{name} must have dtype bool, got {tensor.dtype}")
        if (self.prompt_mask & self.response_mask).any():
            raise ValueError("prompt_mask and response_mask must be disjoint")
        if ((self.prompt_mask | self.response_mask) & (~self.attention_mask)).any():
            raise ValueError("prompt_mask and response_mask cannot be True on padded positions")
        if self.targets is not None and self.targets.shape != shape:
            raise ValueError(f"targets shape {tuple(self.targets.shape)} != input_ids shape {tuple(shape)}")

    @property
    def batch_size(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[1])

    def masked_response_mask(self, mask_token_id: int) -> torch.Tensor:
        return (self.input_ids == mask_token_id) & self.response_mask

    def unmasked_response_mask(self, mask_token_id: int) -> torch.Tensor:
        return (self.input_ids != mask_token_id) & self.response_mask

    def copy_over(self, candidate_ids: torch.Tensor, mask_token_id: int) -> torch.Tensor:
        """Apply MDM copy-over: fill only masked editable response positions."""
        if candidate_ids.shape != self.input_ids.shape:
            raise ValueError(
                f"candidate_ids shape {tuple(candidate_ids.shape)} != {tuple(self.input_ids.shape)}"
            )
        fill_mask = self.masked_response_mask(mask_token_id)
        return torch.where(fill_mask, candidate_ids, self.input_ids)


@runtime_checkable
class MDMBackbone(Protocol):
    """Protocol implemented by both TinyMDM and the LLaDA-8B-Instruct wrapper."""

    hidden_size: int
    vocab_size: int

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return final pre-lm_head hidden states of shape ``[B, L, D]``."""

    def project_hidden(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Project ``[..., D]`` hidden states through ``lm_head`` to ``[..., V]`` logits."""

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        """Toggle activation/gradient checkpointing on transformer layers."""


@dataclass
class MDMAdapter:
    """Uniform adapter providing metered hidden states and sliced-lm_head losses."""

    model: MDMBackbone
    tokens: TokenSpec
    provenance: dict = field(default_factory=dict)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device  # type: ignore[attr-defined]

    @property
    def dtype(self) -> torch.dtype:
        return next(self.model.parameters()).dtype  # type: ignore[attr-defined]

    @property
    def hidden_size(self) -> int:
        return int(self.model.hidden_size)

    def enable_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.model.enable_gradient_checkpointing(enabled)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        meter: ForwardMeter | None = None,
        tag: str = "forward",
    ) -> torch.Tensor:
        """Run one metered backbone forward pass returning ``[B, L, D]`` hidden states."""
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [B, L], got {tuple(input_ids.shape)}")
        bsz, seq_len = int(input_ids.shape[0]), int(input_ids.shape[1])
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        if meter is not None:
            meter.record(batch_size=bsz, seq_len=seq_len, tag=tag, nfe=1)
        return self.model.forward_hidden(input_ids, attention_mask=attention_mask)

    def logits_at(self, hidden_states: torch.Tensor, positions_mask: torch.Tensor) -> torch.Tensor:
        """Project ONLY ``positions_mask`` hidden states ``[N_sel, D] -> [N_sel, V]``."""
        if hidden_states.ndim != 3:
            raise ValueError(f"hidden_states must be 3D [B, L, D], got {tuple(hidden_states.shape)}")
        if positions_mask.shape != hidden_states.shape[:2]:
            raise ValueError(
                f"positions_mask shape {tuple(positions_mask.shape)} != {tuple(hidden_states.shape[:2])}"
            )
        if positions_mask.dtype != torch.bool:
            raise ValueError(f"positions_mask must have dtype bool, got {positions_mask.dtype}")
        if not positions_mask.any():
            empty = hidden_states.reshape(-1, hidden_states.shape[-1])[:0]
            return self.model.project_hidden(empty)
        selected = hidden_states[positions_mask]
        return self.model.project_hidden(selected)

    def forward_logits_at(
        self,
        input_ids: torch.Tensor,
        positions_mask: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        meter: ForwardMeter | None = None,
        tag: str = "forward",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one metered forward pass and return ``(logits_at_positions, hidden_states)``."""
        hidden = self.forward_hidden(input_ids, attention_mask=attention_mask, meter=meter, tag=tag)
        logits = self.logits_at(hidden, positions_mask)
        return logits, hidden

    def sliced_masked_ce(
        self,
        hidden_states: torch.Tensor,
        targets: torch.Tensor,
        loss_mask: torch.Tensor,
        *,
        reduction: str = "mean",
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """Compute cross-entropy ONLY at ``loss_mask`` positions (no full ``[B, L, V]`` logits).

        Unshifted MDM alignment: ``hidden_states[b, i]`` predicts ``targets[b, i]``.
        """
        if targets.shape != hidden_states.shape[:2]:
            raise ValueError(f"targets shape {tuple(targets.shape)} != {tuple(hidden_states.shape[:2])}")
        if loss_mask.shape != hidden_states.shape[:2]:
            raise ValueError(f"loss_mask shape {tuple(loss_mask.shape)} != {tuple(hidden_states.shape[:2])}")
        if loss_mask.dtype != torch.bool:
            raise ValueError(f"loss_mask must have dtype bool, got {loss_mask.dtype}")
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"unsupported reduction {reduction!r}")

        n_sel = int(loss_mask.sum().item())
        ce_dtype = torch.float64 if hidden_states.dtype == torch.float64 else torch.float32
        if n_sel == 0:
            if reduction == "none":
                return hidden_states.new_empty((0,), dtype=ce_dtype)
            return hidden_states.sum().to(ce_dtype) * 0.0

        selected_hidden = hidden_states[loss_mask]
        selected_targets = targets[loss_mask]

        if chunk_size is None or chunk_size <= 0 or n_sel <= chunk_size or reduction == "none":
            logits = self.model.project_hidden(selected_hidden)
            ce_logits = logits if logits.dtype == ce_dtype else logits.to(ce_dtype)
            return F.cross_entropy(ce_logits, selected_targets, reduction=reduction)

        total_loss = hidden_states.new_zeros((), dtype=ce_dtype)
        for start in range(0, n_sel, chunk_size):
            end = min(start + chunk_size, n_sel)
            chunk_logits = self.model.project_hidden(selected_hidden[start:end])
            ce_logits = chunk_logits if chunk_logits.dtype == ce_dtype else chunk_logits.to(ce_dtype)
            total_loss = total_loss + F.cross_entropy(
                ce_logits,
                selected_targets[start:end],
                reduction="sum",
            )
        if reduction == "mean":
            return total_loss / float(n_sel)
        return total_loss

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters() if p.requires_grad)  # type: ignore[attr-defined]

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())  # type: ignore[attr-defined]
