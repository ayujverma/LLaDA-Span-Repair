"""ForwardMeter: strict NFE (Number of Function Evaluations) accounting and budgets."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Iterator


class BudgetExhaustedError(RuntimeError):
    """Raised when a forward call would exceed the configured NFE budget."""


@dataclass
class PhaseStats:
    """Realized forward-pass statistics for a single tag/phase."""

    step_nfes: int = 0
    example_nfes: int = 0
    tokens_processed: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "step_nfes": self.step_nfes,
            "example_nfes": self.example_nfes,
            "tokens_processed": self.tokens_processed,
        }


@dataclass
class ForwardMeter:
    """Counts every backbone forward pass for NFE-matched evaluation and budgeting.

    - ``step_nfes`` counts batched forward calls (or explicit NFE increments).
    - ``example_nfes`` sums ``batch_size * nfe`` across calls.
    - ``tokens_processed`` sums ``batch_size * seq_len * nfe`` across calls.
    Zero-extra-NFE heads (such as ``g_m`` operating on cached drafting hidden states)
    do not call ``forward_hidden`` and therefore incur 0 NFEs.
    """

    budget: int | None = None
    record_events: bool = False
    step_nfes: int = 0
    example_nfes: int = 0
    tokens_processed: int = 0
    by_tag: dict[str, PhaseStats] = field(default_factory=dict)
    events: list[dict[str, int | str]] = field(default_factory=list)
    _tag_stack: list[str] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.budget is not None and self.budget < 0:
            raise ValueError(f"budget must be non-negative, got {self.budget}")

    @property
    def remaining(self) -> int | None:
        if self.budget is None:
            return None
        return self.budget - self.step_nfes

    @property
    def active_tag(self) -> str | None:
        return self._tag_stack[-1] if self._tag_stack else None

    def can_afford(self, nfe: int = 1) -> bool:
        if nfe < 0:
            raise ValueError(f"nfe must be non-negative, got {nfe}")
        if self.budget is None:
            return True
        return self.step_nfes + nfe <= self.budget

    @contextmanager
    def scope(self, tag: str) -> Iterator[ForwardMeter]:
        """Temporarily override the default phase tag for nested forward calls."""
        self._tag_stack.append(tag)
        try:
            yield self
        finally:
            self._tag_stack.pop()

    def record(
        self,
        *,
        batch_size: int = 1,
        seq_len: int = 0,
        tag: str = "forward",
        nfe: int = 1,
    ) -> None:
        if nfe < 0:
            raise ValueError(f"nfe must be non-negative, got {nfe}")
        if batch_size < 0 or seq_len < 0:
            raise ValueError(f"batch_size ({batch_size}) and seq_len ({seq_len}) must be >= 0")
        if self.budget is not None and self.step_nfes + nfe > self.budget:
            raise BudgetExhaustedError(
                f"Forward call (nfe={nfe}, tag={tag!r}) would exceed budget "
                f"{self.budget} (used={self.step_nfes})"
            )

        effective_tag = self.active_tag if (self.active_tag is not None and tag == "forward") else tag
        self.step_nfes += nfe
        self.example_nfes += batch_size * nfe
        self.tokens_processed += batch_size * seq_len * nfe

        stats = self.by_tag.get(effective_tag)
        if stats is None:
            stats = PhaseStats()
            self.by_tag[effective_tag] = stats
        stats.step_nfes += nfe
        stats.example_nfes += batch_size * nfe
        stats.tokens_processed += batch_size * seq_len * nfe

        if self.record_events:
            self.events.append(
                {
                    "tag": effective_tag,
                    "nfe": nfe,
                    "batch_size": batch_size,
                    "seq_len": seq_len,
                    "cum_step_nfes": self.step_nfes,
                }
            )

    def reset(self) -> None:
        self.step_nfes = 0
        self.example_nfes = 0
        self.tokens_processed = 0
        self.by_tag.clear()
        self.events.clear()
        self._tag_stack.clear()

    def summary(self) -> dict:
        return {
            "budget": self.budget,
            "step_nfes": self.step_nfes,
            "remaining": self.remaining,
            "example_nfes": self.example_nfes,
            "tokens_processed": self.tokens_processed,
            "by_tag": {k: v.to_dict() for k, v in self.by_tag.items()},
        }
