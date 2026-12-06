"""Ordinary masked diffusion unmasking sampler (full-sequence or blockwise)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..meter import ForwardMeter
from ..models.contract import MDMAdapter, MDMBatch
from .common import (
    SamplerResult,
    linear_transfer_counts,
    mask_forbidden_logits,
    sample_tokens_and_confidence,
)
from .spans import Span, partition_response_spans


@dataclass(frozen=True)
class OrdinaryConfig:
    steps: int = 32
    temperature: float = 0.0
    remasking: str = "low_confidence"
    block_length: int | None = None
    record_history: bool = False


class OrdinarySampler:
    """Standard iterative confidence-based unmasking under strict ForwardMeter accounting."""

    def __init__(self, config: OrdinaryConfig | None = None) -> None:
        self.config = config or OrdinaryConfig()

    def _unmask_region(
        self,
        adapter: MDMAdapter,
        batch: MDMBatch,
        current_ids: torch.Tensor,
        region_mask: torch.Tensor,
        *,
        steps: int,
        meter: ForwardMeter | None,
        tag: str,
        generator: torch.Generator | None,
        history: list[dict],
    ) -> tuple[torch.Tensor, torch.Tensor | None, int]:
        mask_id = adapter.tokens.mask_token_id
        masked_in_region = (current_ids == mask_id) & region_mask
        n_masked = masked_in_region.sum(dim=1)
        max_masked = int(n_masked.max().item())
        if max_masked == 0 or steps <= 0:
            return current_ids, None, 0

        eff_steps = min(steps, max_masked)
        schedule = linear_transfer_counts(n_masked, eff_steps)
        last_hidden: torch.Tensor | None = None
        used_nfes = 0

        for step in range(eff_steps):
            active_masks = (current_ids == mask_id) & region_mask
            if not active_masks.any():
                break

            hidden = adapter.forward_hidden(
                current_ids,
                attention_mask=batch.attention_mask,
                meter=meter,
                tag=tag,
            )
            used_nfes += 1
            last_hidden = hidden

            logits = adapter.logits_at(hidden, active_masks)
            logits = mask_forbidden_logits(logits, adapter.tokens.forbidden_output_ids)
            cand_flat, conf_flat = sample_tokens_and_confidence(
                logits,
                temperature=self.config.temperature,
                remasking=self.config.remasking,
                generator=generator,
            )

            cand_grid = current_ids.clone()
            cand_grid[active_masks] = cand_flat

            conf_grid = torch.full(
                current_ids.shape,
                float("-inf"),
                dtype=torch.float32,
                device=current_ids.device,
            )
            conf_grid[active_masks] = conf_flat

            commit_mask = torch.zeros_like(active_masks)
            is_last_step = step == eff_steps - 1
            for b in range(current_ids.shape[0]):
                row_active = active_masks[b]
                n_rem = int(row_active.sum().item())
                if n_rem == 0:
                    continue
                if is_last_step:
                    commit_mask[b] = row_active
                else:
                    k = min(int(schedule[b, step].item()), n_rem)
                    if k > 0:
                        _, top_idx = torch.topk(conf_grid[b], k=k)
                        commit_mask[b, top_idx] = True

            # Enforce copy-over: only masked editable response positions may change.
            masked_resp = (current_ids == mask_id) & batch.response_mask
            commit_mask = commit_mask & masked_resp
            current_ids = torch.where(commit_mask, cand_grid, current_ids)

            if self.config.record_history:
                history.append(
                    {
                        "phase": tag,
                        "step": step,
                        "committed": int(commit_mask.sum().item()),
                        "remaining_masks": int(((current_ids == mask_id) & batch.response_mask).sum().item()),
                    }
                )

        return current_ids, last_hidden, used_nfes

    @torch.no_grad()
    def sample(
        self,
        adapter: MDMAdapter,
        batch: MDMBatch,
        *,
        meter: ForwardMeter | None = None,
        steps: int | None = None,
        generator: torch.Generator | None = None,
        tag: str = "draft",
    ) -> SamplerResult:
        total_steps = self.config.steps if steps is None else steps
        current_ids = batch.input_ids.clone()
        mask_id = adapter.tokens.mask_token_id
        history: list[dict] = []

        if not ((current_ids == mask_id) & batch.response_mask).any() or total_steps <= 0:
            return SamplerResult(
                output_ids=current_ids,
                last_hidden=None,
                realized_nfes=0,
                draft_nfes=0,
                repair_nfes=0,
                history=history,
            )

        if self.config.block_length is None:
            current_ids, last_hidden, used = self._unmask_region(
                adapter,
                batch,
                current_ids,
                batch.response_mask,
                steps=total_steps,
                meter=meter,
                tag=tag,
                generator=generator,
                history=history,
            )
            return SamplerResult(
                output_ids=current_ids,
                last_hidden=last_hidden,
                realized_nfes=used,
                draft_nfes=used if tag == "draft" else 0,
                repair_nfes=0 if tag == "draft" else used,
                history=history,
            )

        # Semi-autoregressive blockwise unmasking over response spans.
        spans_per_row: list[list[Span]] = partition_response_spans(batch.response_mask, self.config.block_length)
        max_blocks = max((len(r) for r in spans_per_row), default=0)
        if max_blocks == 0:
            return SamplerResult(
                output_ids=current_ids,
                last_hidden=None,
                realized_nfes=0,
                draft_nfes=0,
                repair_nfes=0,
                history=history,
            )

        # Distribute steps across blocks that actually contain masks.
        active_block_indices = []
        for blk_idx in range(max_blocks):
            blk_mask = torch.zeros_like(batch.response_mask)
            for b, r in enumerate(spans_per_row):
                if blk_idx < len(r):
                    blk_mask[b, r[blk_idx].start : r[blk_idx].end] = True
            if ((current_ids == mask_id) & blk_mask).any():
                active_block_indices.append((blk_mask,))

        if not active_block_indices:
            return SamplerResult(
                output_ids=current_ids,
                last_hidden=None,
                realized_nfes=0,
                draft_nfes=0,
                repair_nfes=0,
                history=history,
            )

        n_active = len(active_block_indices)
        base = max(1, total_steps // n_active)
        rem = max(0, total_steps - base * n_active) if total_steps >= n_active else 0

        total_used = 0
        last_hidden: torch.Tensor | None = None
        for idx, (blk_mask,) in enumerate(active_block_indices):
            remaining_budget = total_steps - total_used
            if remaining_budget <= 0:
                break
            blk_steps = min(remaining_budget, base + (1 if idx < rem else 0))
            current_ids, hidden, used = self._unmask_region(
                adapter,
                batch,
                current_ids,
                blk_mask,
                steps=blk_steps,
                meter=meter,
                tag=tag,
                generator=generator,
                history=history,
            )
            total_used += used
            if hidden is not None:
                last_hidden = hidden

        return SamplerResult(
            output_ids=current_ids,
            last_hidden=last_hidden,
            realized_nfes=total_used,
            draft_nfes=total_used if tag == "draft" else 0,
            repair_nfes=0 if tag == "draft" else total_used,
            history=history,
        )
