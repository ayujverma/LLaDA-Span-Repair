"""On-policy rollout collector with CRB AST labels and batched counterfactual span labeling."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch

from ..data.schema import BenchmarkExample
from ..env import synchronize
from ..eval.runner import TokenizerLike, build_eval_batch
from ..eval.verifiers import verify_example
from ..meter import ForwardMeter
from ..models.contract import MDMAdapter, MDMBatch
from ..sampling import OrdinaryConfig, OrdinarySampler


@dataclass(frozen=True)
class RolloutConfig:
    batch_size: int = 4
    draft_nfes: int = 32
    max_prompt_tokens: int = 384
    max_new_tokens: int = 128
    max_draft_tokens: int = 384
    span_len: int = 16
    block_length: int | None = 32
    temperature: float = 0.0
    run_counterfactual: bool = True
    counterfactual_regen_steps: int = 8
    timeout_s: float = 5.0
    seed: int = 0


@dataclass(frozen=True)
class RolloutRecord:
    example_id: str
    task: str
    split: str
    prompt_ids: list[int]
    draft_ids: list[int]
    passed: bool
    reason: str
    spans: list[tuple[int, int]]
    span_labels: list[float] | None
    token_labels: list[float] | None
    label_source: str
    repaired_draft_ids: list[int] | None = None
    repaired_span_idx: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> RolloutRecord:
        return cls(
            example_id=str(raw["example_id"]),
            task=str(raw["task"]),
            split=str(raw["split"]),
            prompt_ids=[int(x) for x in raw["prompt_ids"]],
            draft_ids=[int(x) for x in raw["draft_ids"]],
            passed=bool(raw["passed"]),
            reason=str(raw["reason"]),
            spans=[(int(s[0]), int(s[1])) for s in raw["spans"]],
            span_labels=[float(x) for x in raw["span_labels"]] if raw.get("span_labels") is not None else None,
            token_labels=[float(x) for x in raw["token_labels"]] if raw.get("token_labels") is not None else None,
            label_source=str(raw["label_source"]),
            repaired_draft_ids=(
                [int(x) for x in raw["repaired_draft_ids"]] if raw.get("repaired_draft_ids") is not None else None
            ),
            repaired_span_idx=int(raw["repaired_span_idx"]) if raw.get("repaired_span_idx") is not None else None,
        )


def write_rollouts(path: Path, records: list[RolloutRecord]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict()) + "\n")
    return len(records)


def read_rollouts(path: Path, limit: int | None = None) -> list[RolloutRecord]:
    out: list[RolloutRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            out.append(RolloutRecord.from_dict(json.loads(line)))
            if limit is not None and len(out) >= limit:
                break
    return out


def _char_span_for_line(text: str, bug_line: int) -> tuple[int, int] | None:
    lines = text.splitlines(keepends=True)
    if bug_line <= 0 or bug_line > len(lines):
        return None
    start = sum(len(lines[i]) for i in range(bug_line - 1))
    end = start + max(1, len(lines[bug_line - 1].rstrip("\r\n")))
    return (start, end)


def map_bug_to_token_labels(
    draft_text: str,
    draft_ids: list[int],
    tokenizer: TokenizerLike,
    *,
    bug_char_span: list[int] | tuple[int, int] | None,
    bug_line: int | None,
) -> list[float]:
    """Map CRB character/line bug location to per-token binary error labels over ``draft_ids``."""
    n_tok = len(draft_ids)
    labels = [0.0] * n_tok
    if n_tok == 0:
        return labels

    char_span: tuple[int, int] | None = None
    if bug_char_span is not None and len(bug_char_span) == 2:
        char_span = (int(bug_char_span[0]), int(bug_char_span[1]))
    elif bug_line is not None:
        char_span = _char_span_for_line(draft_text, int(bug_line))

    if char_span is None:
        return labels

    b_start, b_end = char_span
    if b_end <= b_start:
        b_end = b_start + 1

    # Try HF fast tokenizer offset_mapping first.
    if callable(tokenizer):
        try:
            enc = tokenizer(draft_text, add_special_tokens=False, return_offsets_mapping=True)
            offsets = enc.get("offset_mapping")
            if offsets is not None:
                for idx, (ts, te) in enumerate(offsets[:n_tok]):
                    if te > b_start and ts < b_end:
                        labels[idx] = 1.0
                if any(v > 0.0 for v in labels):
                    return labels
        except Exception:
            pass

    # Byte-level / prefix-length fallback (exact for char tokenizers and robust for others).
    if len(draft_text) == n_tok:
        for idx in range(max(0, b_start), min(n_tok, b_end)):
            labels[idx] = 1.0
        return labels

    prefix_ids = tokenizer.encode(draft_text[:b_start], add_special_tokens=False)
    upto_end_ids = tokenizer.encode(draft_text[:b_end], add_special_tokens=False)
    tok_s = min(max(0, len(prefix_ids)), n_tok - 1)
    tok_e = min(max(tok_s + 1, len(upto_end_ids)), n_tok)
    for idx in range(tok_s, tok_e):
        labels[idx] = 1.0
    return labels


def _partition_spans_len(length: int, span_len: int) -> list[tuple[int, int]]:
    return [(s, min(s + span_len, length)) for s in range(0, length, span_len)]


def _label_failed_draft_counterfactual(
    adapter: MDMAdapter,
    tokenizer: TokenizerLike,
    ex: BenchmarkExample,
    *,
    prompt_ids: list[int],
    draft_ids: list[int],
    spans: list[tuple[int, int]],
    cfg: RolloutConfig,
) -> tuple[list[float] | None, list[float] | None, str, list[int] | None, int | None]:
    """Batch-wipe each span B_m -> [MASK] and test whether regenerating B_m fixes the task."""
    m_spans = len(spans)
    if m_spans == 0:
        return None, None, "ambiguous_fail", None, None

    p_len = len(prompt_ids)
    r_len = len(draft_ids)
    total_len = p_len + r_len
    mask_id = adapter.tokens.mask_token_id
    device = adapter.device

    base_seq = torch.tensor(prompt_ids + draft_ids, dtype=torch.long, device=device)
    input_ids = base_seq.unsqueeze(0).repeat(m_spans, 1)
    for m, (s, e) in enumerate(spans):
        input_ids[m, p_len + s : p_len + e] = mask_id

    attn_mask = torch.ones((m_spans, total_len), dtype=torch.bool, device=device)
    prompt_mask = torch.zeros((m_spans, total_len), dtype=torch.bool, device=device)
    prompt_mask[:, :p_len] = True
    response_mask = torch.zeros((m_spans, total_len), dtype=torch.bool, device=device)
    response_mask[:, p_len:] = True

    cf_batch = MDMBatch(
        input_ids=input_ids,
        attention_mask=attn_mask,
        prompt_mask=prompt_mask,
        response_mask=response_mask,
    )
    regen_sampler = OrdinarySampler(
        OrdinaryConfig(
            steps=cfg.counterfactual_regen_steps,
            temperature=0.0,
            block_length=None,
        )
    )
    res = regen_sampler.sample(adapter, cf_batch, steps=cfg.counterfactual_regen_steps, tag="counterfactual")
    synchronize(device)

    span_labels = [0.0] * m_spans
    tok_labels = [0.0] * r_len
    first_repaired_ids: list[int] | None = None
    first_repaired_idx: int | None = None

    for m, (s, e) in enumerate(spans):
        cand_draft_ids = res.output_ids[m, p_len:total_len].detach().cpu().tolist()
        cand_text = tokenizer.decode(cand_draft_ids, skip_special_tokens=True)
        vres = verify_example(cand_text, ex, timeout_s=cfg.timeout_s)
        if vres.passed:
            span_labels[m] = 1.0
            for t in range(s, e):
                tok_labels[t] = 1.0
            if first_repaired_ids is None:
                first_repaired_ids = cand_draft_ids
                first_repaired_idx = m

    if first_repaired_ids is not None:
        return span_labels, tok_labels, "counterfactual", first_repaired_ids, first_repaired_idx
    return None, None, "ambiguous_fail", None, None


def collect_rollouts(
    adapter: MDMAdapter,
    tokenizer: TokenizerLike,
    examples: list[BenchmarkExample],
    *,
    config: RolloutConfig | None = None,
    progress_fn: Callable[[str], None] | None = None,
) -> list[RolloutRecord]:
    """Collect on-policy LLaDA/TinyMDM drafts and verified span/token error labels."""
    cfg = config or RolloutConfig()
    adapter.model.eval()  # type: ignore[attr-defined]
    sampler = OrdinarySampler(
        OrdinaryConfig(
            steps=cfg.draft_nfes,
            temperature=cfg.temperature,
            block_length=cfg.block_length,
        )
    )

    records: list[RolloutRecord] = []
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

        # Only run OrdinarySampler on chunks that actually have masked positions (non-CRB).
        has_masks = bool((batch.input_ids == adapter.tokens.mask_token_id).any().item())
        if has_masks:
            gen = (
                torch.Generator(device=adapter.device).manual_seed(cfg.seed + start)
                if cfg.temperature > 0.0
                else None
            )
            meter = ForwardMeter(budget=cfg.draft_nfes)
            res = sampler.sample(adapter, batch, meter=meter, generator=gen)
            synchronize(adapter.device)
            output_ids = res.output_ids
        else:
            output_ids = batch.input_ids

        for b, ex in enumerate(chunk):
            p_len = prompt_lens[b]
            r_len = resp_lens[b]
            p_ids = output_ids[b, :p_len].detach().cpu().tolist()
            d_ids = output_ids[b, p_len : p_len + r_len].detach().cpu().tolist()
            spans = _partition_spans_len(r_len, cfg.span_len)

            draft_text = tokenizer.decode(d_ids, skip_special_tokens=True)
            vres = verify_example(draft_text, ex, timeout_s=cfg.timeout_s)

            if ex.task == "crb":
                is_clean = bool(ex.metadata.get("is_clean", False))
                if is_clean:
                    sp_labels = [0.0] * len(spans)
                    tk_labels = [0.0] * r_len
                    src_label = "clean"
                    repaired_ids = None
                    repaired_idx = None
                else:
                    raw_text = ex.initial_draft if ex.initial_draft is not None else draft_text
                    tk_labels = map_bug_to_token_labels(
                        raw_text,
                        d_ids,
                        tokenizer,
                        bug_char_span=ex.metadata.get("bug_char_span"),
                        bug_line=ex.metadata.get("bug_line"),
                    )
                    sp_labels = [
                        1.0 if any(tk_labels[t] >= 0.5 for t in range(s, e)) else 0.0
                        for (s, e) in spans
                    ]
                    if not any(v >= 0.5 for v in sp_labels):
                        # Fallback to ambiguous if truncation or tokenization clipped bug line.
                        sp_labels = None
                        tk_labels = None
                        src_label = "ambiguous_fail"
                    else:
                        src_label = "crb_ast"
                    repaired_ids = None
                    repaired_idx = None
            elif vres.passed:
                sp_labels = [0.0] * len(spans)
                tk_labels = [0.0] * r_len
                src_label = "clean"
                repaired_ids = None
                repaired_idx = None
            elif cfg.run_counterfactual:
                sp_labels, tk_labels, src_label, repaired_ids, repaired_idx = _label_failed_draft_counterfactual(
                    adapter,
                    tokenizer,
                    ex,
                    prompt_ids=p_ids,
                    draft_ids=d_ids,
                    spans=spans,
                    cfg=cfg,
                )
            else:
                sp_labels = None
                tk_labels = None
                src_label = "ambiguous_fail"
                repaired_ids = None
                repaired_idx = None

            records.append(
                RolloutRecord(
                    example_id=ex.example_id,
                    task=ex.task,
                    split=ex.split,
                    prompt_ids=p_ids,
                    draft_ids=d_ids,
                    passed=vres.passed,
                    reason=vres.reason,
                    spans=spans,
                    span_labels=sp_labels,
                    token_labels=tk_labels,
                    label_source=src_label,
                    repaired_draft_ids=repaired_ids,
                    repaired_span_idx=repaired_idx,
                )
            )

        if progress_fn is not None:
            done = min(start + cfg.batch_size, len(examples))
            n_clean = sum(1 for r in records if r.label_source == "clean")
            n_cf = sum(1 for r in records if r.label_source == "counterfactual")
            n_crb = sum(1 for r in records if r.label_source == "crb_ast")
            progress_fn(
                f"[rollouts:{chunk[0].task}/{chunk[0].split}] {done}/{len(examples)} "
                f"clean={n_clean} cf={n_cf} crb={n_crb} elapsed={time.perf_counter() - t_start:.1f}s"
            )

    return records
