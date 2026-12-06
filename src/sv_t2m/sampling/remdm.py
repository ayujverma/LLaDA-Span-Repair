"""Token-level confidence remask-and-regenerate baseline (ReMDM-conf / T2M)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..meter import ForwardMeter
from ..models.contract import MDMAdapter, MDMBatch
from .common import SamplerResult, evaluate_response_token_probs
from .ordinary import OrdinaryConfig, OrdinarySampler


@dataclass(frozen=True)
class ReMDMConfig:
    total_budget: int = 32
    draft_nfes: int | None = None
    remask_k: int = 4
    conf_threshold: float | None = None
    regen_steps_per_round: int = 1
    max_rounds: int | None = None
    temperature: float = 0.0
    remasking: str = "low_confidence"
    block_length: int | None = None
    record_history: bool = False


class ReMDMConfSampler:
    """ReMDM-conf / T2M baseline: scores output token probabilities and wipes low-confidence tokens."""

    def __init__(self, config: ReMDMConfig | None = None) -> None:
        self.config = config or ReMDMConfig()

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

        draft_budget = cfg.draft_nfes if cfg.draft_nfes is not None else max(1, cfg.total_budget // 2)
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

        # Each repair round needs at least 1 scoring NFE + 1 regeneration NFE.
        round_idx = 0
        while (draft_nfes + repair_nfes + 2) <= cfg.total_budget:
            if cfg.max_rounds is not None and round_idx >= cfg.max_rounds:
                break
            round_idx += 1
            if meter is not None and not meter.can_afford(2):
                break

            token_probs, last_hidden = evaluate_response_token_probs(
                adapter,
                batch,
                current_ids,
                meter=meter,
                tag="repair_score",
            )
            repair_nfes += 1

            wipe_mask = torch.zeros_like(batch.response_mask)
            for b in range(current_ids.shape[0]):
                resp = batch.response_mask[b]
                if not resp.any():
                    continue
                scores = torch.where(resp, token_probs[b], torch.full_like(token_probs[b], float("inf")))
                n_resp = int(resp.sum().item())
                k = min(cfg.remask_k, n_resp)
                if k <= 0:
                    continue
                vals, idxs = torch.topk(scores, k=k, largest=False)
                if cfg.conf_threshold is not None:
                    keep = vals < cfg.conf_threshold
                    idxs = idxs[keep]
                if idxs.numel() > 0:
                    wipe_mask[b, idxs] = True

            n_wiped = int(wipe_mask.sum().item())
            if n_wiped == 0:
                break

            remasked_tokens += n_wiped
            wiped_ids = current_ids.clone()
            wiped_ids[wipe_mask] = mask_id

            avail_for_regen = cfg.total_budget - (draft_nfes + repair_nfes)
            if meter is not None and meter.remaining is not None:
                avail_for_regen = min(avail_for_regen, meter.remaining)
            regen_steps = min(cfg.regen_steps_per_round, avail_for_regen)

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
                history.append({"phase": "remdm_round", "wiped_tokens": n_wiped, "regen_nfes": regen_res.realized_nfes})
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
