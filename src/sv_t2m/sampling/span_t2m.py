"""Span-T2M sampler: zero-extra-NFE span scoring + whole-block [MASK] wipe and regeneration."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..meter import ForwardMeter
from ..models.contract import MDMAdapter, MDMBatch
from .common import SamplerResult
from .ordinary import OrdinaryConfig, OrdinarySampler
from .spans import (
    SpanScorer,
    TokenConfidenceSpanScorer,
    build_span_wipe_mask,
    partition_response_spans,
)


@dataclass(frozen=True)
class SpanT2MConfig:
    total_budget: int = 32
    draft_nfes: int | None = None
    span_len: int = 16
    top_k_spans: int = 1
    threshold: float | None = None
    regen_steps_per_round: int = 4
    max_rounds: int | None = None
    zero_extra_nfe_score: bool = True
    temperature: float = 0.0
    remasking: str = "low_confidence"
    block_length: int | None = None
    record_history: bool = False


class SpanT2MSampler:
    """Whole-block [MASK] wipe and multi-step regeneration within a fixed NFE budget."""

    def __init__(
        self,
        config: SpanT2MConfig | None = None,
        span_scorer: SpanScorer | None = None,
    ) -> None:
        self.config = config or SpanT2MConfig()
        self.span_scorer: SpanScorer = span_scorer or TokenConfidenceSpanScorer()

    @torch.no_grad()
    def sample(
        self,
        adapter: MDMAdapter,
        batch: MDMBatch,
        *,
        meter: ForwardMeter | None = None,
        generator: torch.Generator | None = None,
    ) -> SamplerResult:
        cfg = self.config
        if cfg.total_budget <= 0:
            raise ValueError(f"total_budget must be positive, got {cfg.total_budget}")

        default_repair = max(1, cfg.total_budget // 4)
        draft_budget = cfg.draft_nfes if cfg.draft_nfes is not None else max(1, cfg.total_budget - default_repair)
        draft_budget = min(draft_budget, cfg.total_budget)

        ord_sampler = OrdinarySampler(
            OrdinaryConfig(
                steps=draft_budget,
                temperature=cfg.temperature,
                remasking=cfg.remasking,
                block_length=cfg.block_length,
                record_history=cfg.record_history,
            )
        )
        draft_res = ord_sampler.sample(adapter, batch, meter=meter, steps=draft_budget, generator=generator, tag="draft")

        current_ids = draft_res.output_ids
        last_hidden = draft_res.last_hidden
        draft_nfes = draft_res.realized_nfes
        repair_nfes = 0
        remasked_tokens = 0
        remasked_spans = 0
        history = list(draft_res.history)
        mask_id = adapter.tokens.mask_token_id

        spans_per_row = partition_response_spans(batch.response_mask, cfg.span_len)

        round_idx = 0
        while True:
            if cfg.max_rounds is not None and round_idx >= cfg.max_rounds:
                break
            round_idx += 1
            remaining = cfg.total_budget - (draft_nfes + repair_nfes)
            if meter is not None and meter.remaining is not None:
                remaining = min(remaining, meter.remaining)

            need_score_nfe = (not cfg.zero_extra_nfe_score) or (last_hidden is None)
            min_needed = (1 if need_score_nfe else 0) + 1
            if remaining < min_needed:
                break

            if need_score_nfe:
                last_hidden = adapter.forward_hidden(
                    current_ids,
                    attention_mask=batch.attention_mask,
                    meter=meter,
                    tag="repair_score",
                )
                repair_nfes += 1
                remaining -= 1

            assert last_hidden is not None
            scores_per_row = self.span_scorer.score_spans(adapter, batch, current_ids, last_hidden, spans_per_row)

            selected_indices: list[list[int]] = []
            for row_scores in scores_per_row:
                if row_scores.numel() == 0 or cfg.top_k_spans <= 0:
                    selected_indices.append([])
                    continue
                k = min(cfg.top_k_spans, int(row_scores.numel()))
                vals, idxs = torch.topk(row_scores, k=k, largest=True)
                if cfg.threshold is not None:
                    idxs = idxs[vals > cfg.threshold]
                selected_indices.append([int(i) for i in idxs.tolist()])

            n_spans_sel = sum(len(x) for x in selected_indices)
            if n_spans_sel == 0:
                break

            wipe_mask = build_span_wipe_mask(spans_per_row, selected_indices, current_ids.shape, current_ids.device)
            wipe_mask = wipe_mask & batch.response_mask
            n_wiped = int(wipe_mask.sum().item())
            if n_wiped == 0:
                break

            remasked_spans += n_spans_sel
            remasked_tokens += n_wiped

            wiped_ids = current_ids.clone()
            wiped_ids[wipe_mask] = mask_id

            regen_steps = min(cfg.regen_steps_per_round, remaining)
            wiped_batch = MDMBatch(
                input_ids=wiped_ids,
                attention_mask=batch.attention_mask,
                prompt_mask=batch.prompt_mask,
                response_mask=batch.response_mask,
                targets=batch.targets,
            )
            regen_sampler = OrdinarySampler(
                OrdinaryConfig(
                    steps=regen_steps,
                    temperature=cfg.temperature,
                    remasking=cfg.remasking,
                    block_length=None,
                    record_history=cfg.record_history,
                )
            )
            regen_res = regen_sampler.sample(
                adapter,
                wiped_batch,
                meter=meter,
                steps=regen_steps,
                generator=generator,
                tag="repair_regen",
            )
            current_ids = regen_res.output_ids
            if regen_res.last_hidden is not None:
                last_hidden = regen_res.last_hidden
            repair_nfes += regen_res.realized_nfes
            if cfg.record_history:
                history.append(
                    {
                        "phase": "span_t2m_round",
                        "wiped_spans": n_spans_sel,
                        "wiped_tokens": n_wiped,
                        "regen_nfes": regen_res.realized_nfes,
                    }
                )
                history.extend(regen_res.history)

        return SamplerResult(
            output_ids=current_ids,
            last_hidden=last_hidden,
            realized_nfes=draft_nfes + repair_nfes,
            draft_nfes=draft_nfes,
            repair_nfes=repair_nfes,
            remasked_tokens=remasked_tokens,
            remasked_spans=remasked_spans,
            history=history,
        )
