"""Stage 4 inference baselines under strict ForwardMeter parity: PRISM (token) and DiVR (search)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch
import torch.nn.functional as F

from ..meter import ForwardMeter
from ..models.contract import MDMAdapter, MDMBatch

if TYPE_CHECKING:
    class _TokenProbeLike(Protocol):
        def forward_token_logits(self, hidden_states: torch.Tensor) -> torch.Tensor: ...
from .common import SamplerResult
from .ordinary import OrdinaryConfig, OrdinarySampler
from .spans import (
    SpanScorer,
    TokenConfidenceSpanScorer,
    build_span_wipe_mask,
    partition_response_spans,
)


@dataclass(frozen=True)
class PRISMConfig:
    total_budget: int = 32
    draft_nfes: int | None = None
    remask_k: int = 8
    threshold: float | None = 0.5
    regen_steps_per_round: int = 4
    max_rounds: int | None = 1
    zero_extra_nfe_score: bool = True
    temperature: float = 0.0
    remasking: str = "low_confidence"
    block_length: int | None = None
    record_history: bool = False


class PRISMTokenRemaskSampler:
    """PRISM token-level probe + token remask/regenerate baseline on frozen or LoRA generator."""

    def __init__(
        self,
        config: PRISMConfig | None = None,
        token_probe: _TokenProbeLike | None = None,
    ) -> None:
        self.config = config or PRISMConfig()
        self.token_probe = token_probe

    def _score_tokens(
        self,
        adapter: MDMAdapter,
        batch: MDMBatch,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.token_probe is not None:
            return torch.sigmoid(self.token_probe.forward_token_logits(hidden_states)).float()
        # Fallback if no PRISM probe provided: 1 - max token probability
        risk = torch.zeros(batch.response_mask.shape, dtype=torch.float32, device=hidden_states.device)
        if batch.response_mask.any():
            logits = adapter.logits_at(hidden_states, batch.response_mask)
            max_p = F.softmax(logits.float(), dim=-1).max(dim=-1).values
            risk[batch.response_mask] = 1.0 - max_p
        return risk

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
        history = list(draft_res.history)
        mask_id = adapter.tokens.mask_token_id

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
                    tag="prism_score",
                )
                repair_nfes += 1
                remaining -= 1

            assert last_hidden is not None
            tok_risk = self._score_tokens(adapter, batch, last_hidden)
            tok_risk = tok_risk.masked_fill(~batch.response_mask, float("-inf"))

            wipe_mask = torch.zeros_like(batch.response_mask)
            for b in range(current_ids.shape[0]):
                n_resp = int(batch.response_mask[b].sum().item())
                if n_resp == 0 or cfg.remask_k <= 0:
                    continue
                k = min(cfg.remask_k, n_resp)
                vals, idxs = torch.topk(tok_risk[b], k=k, largest=True)
                if cfg.threshold is not None:
                    idxs = idxs[vals > cfg.threshold]
                if idxs.numel() > 0:
                    wipe_mask[b, idxs] = True

            n_wiped = int(wipe_mask.sum().item())
            if n_wiped == 0:
                break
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
                tag="prism_regen",
            )
            current_ids = regen_res.output_ids
            if regen_res.last_hidden is not None:
                last_hidden = regen_res.last_hidden
            repair_nfes += regen_res.realized_nfes
            if cfg.record_history:
                history.append({"phase": "prism_round", "wiped_tokens": n_wiped, "regen_nfes": regen_res.realized_nfes})
                history.extend(regen_res.history)

        return SamplerResult(
            output_ids=current_ids,
            last_hidden=last_hidden,
            realized_nfes=draft_nfes + repair_nfes,
            draft_nfes=draft_nfes,
            repair_nfes=repair_nfes,
            remasked_tokens=remasked_tokens,
            remasked_spans=0,
            history=history,
        )


@dataclass(frozen=True)
class DiVRConfig:
    total_budget: int = 32
    draft_nfes: int | None = None
    span_len: int = 16
    top_k_spans: int = 1
    threshold: float | None = 0.5
    num_candidates: int = 2
    candidate_regen_steps: int = 2
    candidate_temperature: float = 0.7
    temperature: float = 0.0
    remasking: str = "low_confidence"
    block_length: int | None = None
    record_history: bool = False


class DiVRSearchSampler:
    """DiVR-style inference verification + multi-candidate block search baseline within budget."""

    def __init__(
        self,
        config: DiVRConfig | None = None,
        verifier: SpanScorer | None = None,
    ) -> None:
        self.config = config or DiVRConfig()
        self.verifier: SpanScorer = verifier or TokenConfidenceSpanScorer(pooling="mean")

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

        # Reserve ~25-35% of budget for verification + candidate search
        default_search = max(2, cfg.total_budget // 3)
        draft_budget = cfg.draft_nfes if cfg.draft_nfes is not None else max(1, cfg.total_budget - default_search)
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

        def _remaining() -> int:
            rem = cfg.total_budget - (draft_nfes + repair_nfes)
            if meter is not None and meter.remaining is not None:
                rem = min(rem, meter.remaining)
            return rem

        remaining = _remaining()
        if remaining >= 2:
            if last_hidden is None:
                last_hidden = adapter.forward_hidden(
                    current_ids,
                    attention_mask=batch.attention_mask,
                    meter=meter,
                    tag="divr_score_init",
                )
                repair_nfes += 1
                remaining = _remaining()

            assert last_hidden is not None
            init_scores = self.verifier.score_spans(adapter, batch, current_ids, last_hidden, spans_per_row)
            selected_indices: list[list[int]] = []
            baseline_risk: list[float] = []
            for row_scores in init_scores:
                if row_scores.numel() == 0 or cfg.top_k_spans <= 0:
                    selected_indices.append([])
                    baseline_risk.append(0.0)
                    continue
                k = min(cfg.top_k_spans, int(row_scores.numel()))
                vals, idxs = torch.topk(row_scores, k=k, largest=True)
                baseline_risk.append(float(row_scores.max().item()))
                if cfg.threshold is not None:
                    idxs = idxs[vals > cfg.threshold]
                selected_indices.append([int(i) for i in idxs.tolist()])

            wipe_mask = build_span_wipe_mask(spans_per_row, selected_indices, current_ids.shape, current_ids.device)
            wipe_mask = wipe_mask & batch.response_mask
            n_spans_sel = sum(len(x) for x in selected_indices)
            n_wiped = int(wipe_mask.sum().item())

            if n_spans_sel > 0 and n_wiped > 0 and remaining >= 2:
                remasked_spans += n_spans_sel
                remasked_tokens += n_wiped
                wiped_ids = current_ids.clone()
                wiped_ids[wipe_mask] = mask_id

                # Keep best per batch row independently (starts as baseline draft).
                best_ids = current_ids.clone()
                best_hidden = last_hidden.clone()
                best_risk = list(baseline_risk)

                n_cands = max(1, cfg.num_candidates)
                for cand_idx in range(n_cands):
                    remaining = _remaining()
                    # Need >= 1 regen step + 1 verifier pass on completed candidate
                    if remaining < 2:
                        break
                    regen_steps = min(cfg.candidate_regen_steps, remaining - 1)
                    cand_temp = cfg.candidate_temperature if (n_cands > 1 or cand_idx > 0) else cfg.temperature
                    wiped_batch = MDMBatch(
                        input_ids=wiped_ids,
                        attention_mask=batch.attention_mask,
                        prompt_mask=batch.prompt_mask,
                        response_mask=batch.response_mask,
                        targets=batch.targets,
                    )
                    cand_sampler = OrdinarySampler(
                        OrdinaryConfig(
                            steps=regen_steps,
                            temperature=cand_temp,
                            remasking=cfg.remasking,
                            block_length=None,
                            record_history=cfg.record_history,
                        )
                    )
                    cand_res = cand_sampler.sample(
                        adapter,
                        wiped_batch,
                        meter=meter,
                        steps=regen_steps,
                        generator=generator,
                        tag=f"divr_cand_{cand_idx}",
                    )
                    repair_nfes += cand_res.realized_nfes

                    # Explicit verification forward pass on the completed candidate (strict NFE accounting)
                    if _remaining() < 1:
                        break
                    cand_hidden = adapter.forward_hidden(
                        cand_res.output_ids,
                        attention_mask=batch.attention_mask,
                        meter=meter,
                        tag=f"divr_verify_{cand_idx}",
                    )
                    repair_nfes += 1
                    cand_scores = self.verifier.score_spans(
                        adapter, batch, cand_res.output_ids, cand_hidden, spans_per_row
                    )
                    for b, rs in enumerate(cand_scores):
                        if not selected_indices[b] or rs.numel() == 0:
                            continue
                        r = float(rs.max().item())
                        if r < best_risk[b] or best_ids[b].equal(current_ids[b]):
                            # Accept lower-risk candidate (or first repaired candidate over faulty initial draft)
                            best_risk[b] = r
                            best_ids[b] = cand_res.output_ids[b]
                            best_hidden[b] = cand_hidden[b]

                current_ids = best_ids
                last_hidden = best_hidden
                if cfg.record_history:
                    history.append(
                        {
                            "phase": "divr_search",
                            "wiped_spans": n_spans_sel,
                            "wiped_tokens": n_wiped,
                            "repair_nfes": repair_nfes,
                        }
                    )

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
