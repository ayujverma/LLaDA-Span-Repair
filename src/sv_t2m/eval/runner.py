"""Batched NFE-matched evaluation runner for Stage 2+ benchmarks."""

from __future__ import annotations

import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Protocol

import torch

from ..data.schema import BenchmarkExample
from ..env import synchronize
from ..meter import ForwardMeter

if TYPE_CHECKING:
    from ..detector.head import PRISMTokenProbe
from ..models.contract import MDMAdapter, MDMBatch
from ..sampling import (
    DiVRConfig,
    DiVRSearchSampler,
    OrdinaryConfig,
    OrdinarySampler,
    PRISMConfig,
    PRISMTokenRemaskSampler,
    ReMDMConfSampler,
    ReMDMConfig,
    SamplerResult,
    SpanScorer,
    SpanT2MConfig,
    SpanT2MSampler,
)
from .verifiers import verify_example


class TokenizerLike(Protocol):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...
    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str: ...


@dataclass(frozen=True)
class EvalConfig:
    batch_size: int = 4
    max_prompt_tokens: int = 384
    max_new_tokens: int = 128
    max_draft_tokens: int = 384
    span_len: int = 16
    block_length: int | None = 32
    temperature: float = 0.0
    remask_k: int = 8
    det_threshold: float | None = 0.5
    divr_candidates: int = 2
    max_repair_rounds: int | None = 1
    timeout_s: float = 5.0
    seed: int = 0


def format_prompt_ids(prompt: str, tokenizer: TokenizerLike, *, max_prompt_tokens: int) -> list[int]:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            templated = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
            ids = list(tokenizer.encode(templated, add_special_tokens=False))
        except Exception:
            ids = list(tokenizer.encode(prompt, add_special_tokens=True))
    else:
        ids = list(tokenizer.encode(prompt, add_special_tokens=False))

    if len(ids) > max_prompt_tokens:
        ids = ids[-max_prompt_tokens:]
    return ids


def build_eval_batch(
    examples: list[BenchmarkExample],
    tokenizer: TokenizerLike,
    *,
    mask_token_id: int,
    pad_token_id: int,
    max_prompt_tokens: int,
    max_new_tokens: int,
    max_draft_tokens: int = 384,
    device: torch.device,
) -> tuple[MDMBatch, list[int], list[int]]:
    """Tokenize and pad a batch of from-scratch or CRB in-place revision examples."""
    rows_input: list[list[int]] = []
    prompt_lens: list[int] = []
    resp_lens: list[int] = []

    for ex in examples:
        p_ids = format_prompt_ids(ex.prompt, tokenizer, max_prompt_tokens=max_prompt_tokens)
        if ex.task == "crb" and ex.initial_draft is not None:
            r_ids = list(tokenizer.encode(ex.initial_draft, add_special_tokens=False))
            if len(r_ids) > max_draft_tokens:
                r_ids = r_ids[:max_draft_tokens]
        else:
            r_ids = [mask_token_id] * max_new_tokens

        prompt_lens.append(len(p_ids))
        resp_lens.append(len(r_ids))
        rows_input.append(p_ids + r_ids)

    bsz = len(examples)
    max_len = max((len(r) for r in rows_input), default=0)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    prompt_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    response_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)

    for b, row in enumerate(rows_input):
        p_len = prompt_lens[b]
        r_len = resp_lens[b]
        tot = p_len + r_len
        if tot > 0:
            input_ids[b, :tot] = torch.tensor(row, dtype=torch.long, device=device)
            attn_mask[b, :tot] = True
        if p_len > 0:
            prompt_mask[b, :p_len] = True
        if r_len > 0:
            response_mask[b, p_len:tot] = True

    batch = MDMBatch(
        input_ids=input_ids,
        attention_mask=attn_mask,
        prompt_mask=prompt_mask,
        response_mask=response_mask,
    )
    return batch, prompt_lens, resp_lens


def build_sampler(
    name: str,
    *,
    budget: int,
    cfg: EvalConfig,
    span_scorer: SpanScorer | None = None,
    prism_probe: PRISMTokenProbe | None = None,
):
    if name in ("ordinary", "cdlm"):
        return OrdinarySampler(
            OrdinaryConfig(
                steps=budget,
                temperature=cfg.temperature,
                block_length=cfg.block_length,
            )
        )
    if name in ("remdm_conf", "scope"):
        draft_nfes = max(1, budget // 2)
        return ReMDMConfSampler(
            ReMDMConfig(
                total_budget=budget,
                draft_nfes=draft_nfes,
                remask_k=cfg.remask_k,
                regen_steps_per_round=1,
                temperature=cfg.temperature,
                block_length=cfg.block_length,
            )
        )
    if name == "span_t2m":
        repair_nfes = max(1, budget // 4)
        draft_nfes = max(1, budget - repair_nfes)
        return SpanT2MSampler(
            SpanT2MConfig(
                total_budget=budget,
                draft_nfes=draft_nfes,
                span_len=cfg.span_len,
                top_k_spans=1,
                regen_steps_per_round=repair_nfes,
                zero_extra_nfe_score=True,
                temperature=cfg.temperature,
                block_length=cfg.block_length,
            )
        )
    if name == "sv_t2m":
        repair_nfes = max(1, budget // 4)
        draft_nfes = max(1, budget - repair_nfes)
        return SpanT2MSampler(
            SpanT2MConfig(
                total_budget=budget,
                draft_nfes=draft_nfes,
                span_len=cfg.span_len,
                top_k_spans=1,
                threshold=cfg.det_threshold,
                regen_steps_per_round=repair_nfes,
                max_rounds=cfg.max_repair_rounds,
                zero_extra_nfe_score=True,
                temperature=cfg.temperature,
                block_length=cfg.block_length,
            ),
            span_scorer=span_scorer,
        )
    if name == "prism_frozen":
        repair_nfes = max(1, budget // 4)
        draft_nfes = max(1, budget - repair_nfes)
        return PRISMTokenRemaskSampler(
            PRISMConfig(
                total_budget=budget,
                draft_nfes=draft_nfes,
                remask_k=cfg.remask_k,
                threshold=cfg.det_threshold,
                regen_steps_per_round=repair_nfes,
                max_rounds=cfg.max_repair_rounds,
                zero_extra_nfe_score=True,
                temperature=cfg.temperature,
                block_length=cfg.block_length,
            ),
            token_probe=prism_probe,
        )
    if name == "divr":
        search_reserve = max(2, budget // 3)
        draft_nfes = max(1, budget - search_reserve)
        cand_steps = max(1, (search_reserve - cfg.divr_candidates) // max(1, cfg.divr_candidates))
        return DiVRSearchSampler(
            DiVRConfig(
                total_budget=budget,
                draft_nfes=draft_nfes,
                span_len=cfg.span_len,
                top_k_spans=1,
                threshold=cfg.det_threshold,
                num_candidates=cfg.divr_candidates,
                candidate_regen_steps=cand_steps,
                temperature=cfg.temperature,
                block_length=cfg.block_length,
            ),
            verifier=span_scorer,
        )
    raise ValueError(
        f"Unknown sampler {name!r}; expected one of ordinary, cdlm, remdm_conf, scope, span_t2m, sv_t2m, prism_frozen, divr"
    )


def evaluate_benchmark(
    adapter: MDMAdapter,
    tokenizer: TokenizerLike,
    examples: list[BenchmarkExample],
    *,
    sampler_name: str,
    budget: int,
    config: EvalConfig | None = None,
    span_scorer: SpanScorer | None = None,
    prism_probe: PRISMTokenProbe | None = None,
    out_dir: Path | None = None,
    progress_fn: Callable[[str], None] | None = None,
) -> dict:
    """Evaluate a sampler on ``examples`` under strict NFE metering with zero denominator drops."""
    if not examples:
        raise ValueError("examples must be non-empty")

    cfg = config or EvalConfig()
    sampler = build_sampler(
        sampler_name,
        budget=budget,
        cfg=cfg,
        span_scorer=span_scorer,
        prism_probe=prism_probe,
    )
    adapter.model.eval()  # type: ignore[attr-defined]

    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    records: list[dict] = []
    reasons: Counter[str] = Counter()

    total_step_nfes = 0
    total_example_nfes = 0
    total_remasked_tokens = 0
    total_remasked_spans = 0
    n_passed = 0
    n_buggy = 0
    n_hit1 = 0
    n_clean = 0
    n_clean_damaged = 0

    t_start = time.perf_counter()
    for start in range(0, len(examples), cfg.batch_size):
        chunk = examples[start : start + cfg.batch_size]
        batch, prompt_lens, resp_lens = build_eval_batch(
            chunk,
            tokenizer,
            mask_token_id=adapter.tokens.mask_token_id,
            pad_token_id=adapter.tokens.pad_token_id,
            max_prompt_tokens=cfg.max_prompt_tokens,
            max_new_tokens=cfg.max_new_tokens,
            max_draft_tokens=cfg.max_draft_tokens,
            device=adapter.device,
        )

        meter = ForwardMeter(budget=budget)
        # Note: if generator needs to match tensor device for multinomial/rand when temp>0:
        sample_gen = None
        if cfg.temperature > 0.0:
            sample_gen = torch.Generator(device=adapter.device).manual_seed(cfg.seed + start)

        res: SamplerResult = sampler.sample(adapter, batch, meter=meter, generator=sample_gen)
        synchronize(adapter.device)

        total_step_nfes += meter.step_nfes
        total_example_nfes += meter.example_nfes
        total_remasked_tokens += res.remasked_tokens
        total_remasked_spans += res.remasked_spans

        for b, ex in enumerate(chunk):
            p_len = prompt_lens[b]
            r_len = resp_lens[b]
            resp_ids = res.output_ids[b, p_len : p_len + r_len].detach().cpu().tolist()
            prediction = tokenizer.decode(resp_ids, skip_special_tokens=True)
            vres = verify_example(prediction, ex, timeout_s=cfg.timeout_s)

            if vres.passed:
                n_passed += 1
            reasons[vres.reason] += 1
            if vres.hit_at_1 is not None:
                n_buggy += 1
                if vres.hit_at_1:
                    n_hit1 += 1
            if vres.clean_damaged is not None:
                n_clean += 1
                if vres.clean_damaged:
                    n_clean_damaged += 1

            records.append(
                {
                    "example_id": ex.example_id,
                    "task": ex.task,
                    "sampler": sampler_name,
                    "budget": budget,
                    "realized_batch_nfes": meter.step_nfes,
                    "passed": vres.passed,
                    "reason": vres.reason,
                    "hit_at_1": vres.hit_at_1,
                    "clean_damaged": vres.clean_damaged,
                    "prediction": prediction,
                }
            )

        if progress_fn is not None:
            done = min(start + cfg.batch_size, len(examples))
            progress_fn(
                f"[{ex_task_label(chunk)}] {sampler_name} B={budget}: {done}/{len(examples)} "
                f"pass={n_passed}/{done} elapsed={time.perf_counter() - t_start:.1f}s"
            )

    wall_s = time.perf_counter() - t_start
    n = len(examples)
    summary = {
        "task": examples[0].task,
        "split": examples[0].split,
        "sampler": sampler_name,
        "budget": budget,
        "n_examples": n,
        "n_passed": n_passed,
        "accuracy": n_passed / n,
        "crb_buggy_count": n_buggy,
        "crb_hit_at_1": (n_hit1 / n_buggy) if n_buggy > 0 else None,
        "clean_control_count": n_clean,
        "clean_damage_rate": (n_clean_damaged / n_clean) if n_clean > 0 else None,
        "mean_realized_nfes": total_example_nfes / n,
        "total_step_nfes": total_step_nfes,
        "total_example_nfes": total_example_nfes,
        "mean_remasked_tokens": total_remasked_tokens / n,
        "mean_remasked_spans": total_remasked_spans / n,
        "wall_clock_s": round(wall_s, 3),
        "examples_per_sec": round(n / max(wall_s, 1e-6), 3),
        "failure_reasons": dict(reasons),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    return summary


def ex_task_label(chunk: list[BenchmarkExample]) -> str:
    return chunk[0].task if chunk else "eval"
