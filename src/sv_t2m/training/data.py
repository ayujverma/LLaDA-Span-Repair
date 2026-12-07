"""Training corpus construction and Pass-1 no_grad imperfect-draft builder for Stage 4."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

import torch

from ..data.schema import BenchmarkExample, read_jsonl
from ..detector.rollouts import RolloutRecord, map_bug_to_token_labels, read_rollouts
from ..eval.runner import TokenizerLike, format_prompt_ids
from ..meter import ForwardMeter
from ..models.contract import MDMAdapter
from ..sampling.common import mask_forbidden_logits, sample_tokens_and_confidence


@dataclass(frozen=True)
class TrainItem:
    """Single training example unifying CRB, from-scratch gold references, and on-policy rollouts."""

    example_id: str
    task: str
    prompt_ids: list[int]
    gold_ids: list[int] | None  # Target tokens for L_rep / L_mask (None for ambiguous_fail)
    draft_ids: list[int] | None  # Pre-existing draft (CRB or on-policy rollout)
    spans: list[tuple[int, int]]
    span_labels: list[float] | None
    token_labels: list[float] | None
    label_source: str  # "gold_ref", "crb_ast", "clean", "counterfactual", "ambiguous_fail"
    repaired_span_idx: int | None = None


def _partition_spans(length: int, span_len: int) -> list[tuple[int, int]]:
    return [(s, min(s + span_len, length)) for s in range(0, length, span_len)]


def build_training_corpus(
    *,
    data_dir: Path,
    tokenizer: TokenizerLike,
    rollouts_path: Path | None = None,
    tasks: tuple[str, ...] = ("crb", "countdown", "gsm8k"),
    max_prompt_tokens: int = 384,
    max_target_tokens: int = 128,
    max_draft_tokens: int = 384,
    span_len: int = 16,
    max_per_task: int | None = None,
) -> list[TrainItem]:
    """Assemble training items from train splits and optional Stage 3 on-policy rollouts."""
    items: list[TrainItem] = []

    for task in tasks:
        path = data_dir / task / "train.jsonl"
        if not path.is_file():
            continue
        rows = read_jsonl(path, limit=max_per_task)
        for ex in rows:
            p_ids = format_prompt_ids(ex.prompt, tokenizer, max_prompt_tokens=max_prompt_tokens)
            if task == "crb":
                if not ex.reference_solution or ex.initial_draft is None:
                    continue
                g_ids = list(tokenizer.encode(ex.reference_solution, add_special_tokens=False))[:max_draft_tokens]
                d_ids = list(tokenizer.encode(ex.initial_draft, add_special_tokens=False))[:max_draft_tokens]
                # Align lengths when CRB mutation altered token count slightly.
                min_len = min(len(g_ids), len(d_ids))
                if min_len == 0:
                    continue
                is_clean = bool(ex.metadata.get("is_clean", False))
                spans = _partition_spans(len(d_ids), span_len)
                if is_clean:
                    tk_labels = [0.0] * len(d_ids)
                    sp_labels = [0.0] * len(spans)
                    src = "clean"
                else:
                    tk_labels = map_bug_to_token_labels(
                        ex.initial_draft,
                        d_ids,
                        tokenizer,
                        bug_char_span=ex.metadata.get("bug_char_span"),
                        bug_line=ex.metadata.get("bug_line"),
                    )
                    sp_labels = [
                        1.0 if any(tk_labels[t] >= 0.5 for t in range(s, e)) else 0.0 for s, e in spans
                    ]
                    if not any(v >= 0.5 for v in sp_labels):
                        continue
                    src = "crb_ast"
                # Pad/trim gold to draft length for aligned repair supervision on faulty span.
                if len(g_ids) == len(d_ids):
                    aligned_gold = g_ids
                else:
                    # Only supervise L_rep cleanly when token lengths match (operator/literal/id swaps).
                    aligned_gold = None
                items.append(
                    TrainItem(
                        example_id=ex.example_id,
                        task=task,
                        prompt_ids=p_ids,
                        gold_ids=aligned_gold,
                        draft_ids=d_ids,
                        spans=spans,
                        span_labels=sp_labels,
                        token_labels=tk_labels,
                        label_source=src,
                    )
                )
            else:
                if not ex.reference_solution:
                    continue
                ref_text = ex.reference_solution
                if task == "countdown" and "Answer:" not in ref_text:
                    ref_text = f"Answer: {ref_text}"
                g_ids = list(tokenizer.encode(ref_text, add_special_tokens=False))[:max_target_tokens]
                if not g_ids:
                    continue
                spans = _partition_spans(len(g_ids), span_len)
                items.append(
                    TrainItem(
                        example_id=ex.example_id,
                        task=task,
                        prompt_ids=p_ids,
                        gold_ids=g_ids,
                        draft_ids=None,
                        spans=spans,
                        span_labels=None,
                        token_labels=None,
                        label_source="gold_ref",
                    )
                )

    if rollouts_path is not None and rollouts_path.is_file():
        rollouts: list[RolloutRecord] = read_rollouts(rollouts_path)
        for r in rollouts:
            if r.task == "crb":
                continue  # CRB already loaded directly above
            if r.label_source == "counterfactual" and r.repaired_draft_ids is not None:
                items.append(
                    TrainItem(
                        example_id=f"{r.example_id}#cf",
                        task=r.task,
                        prompt_ids=r.prompt_ids,
                        gold_ids=r.repaired_draft_ids,
                        draft_ids=r.draft_ids,
                        spans=r.spans,
                        span_labels=r.span_labels,
                        token_labels=r.token_labels,
                        label_source="counterfactual",
                        repaired_span_idx=r.repaired_span_idx,
                    )
                )
            elif r.label_source in ("clean", "ambiguous_fail"):
                items.append(
                    TrainItem(
                        example_id=f"{r.example_id}#{r.label_source}",
                        task=r.task,
                        prompt_ids=r.prompt_ids,
                        gold_ids=r.draft_ids if r.passed else None,
                        draft_ids=r.draft_ids,
                        spans=r.spans,
                        span_labels=r.span_labels,
                        token_labels=r.token_labels,
                        label_source=r.label_source,
                    )
                )

    return items


@dataclass
class PreparedMicroBatch:
    """Tensors produced in no_grad Pass 1 for sequential L_rep, L_mask, and L_det backwards."""

    # L_rep: repair masked faulty span(s) conditioned on imperfect surrounding draft context y_{\B_m}
    rep_input_ids: torch.Tensor
    rep_attn_mask: torch.Tensor
    rep_targets: torch.Tensor
    rep_loss_mask: torch.Tensor

    # L_mask: standard MDLM masked CE regularization
    mask_input_ids: torch.Tensor
    mask_attn_mask: torch.Tensor
    mask_targets: torch.Tensor
    mask_loss_mask: torch.Tensor

    # L_det: span detector input (full un-wiped imperfect draft) & span/bag labels
    det_input_ids: torch.Tensor
    det_attn_mask: torch.Tensor
    det_spans: list[list[tuple[int, int]]]
    det_span_labels: list[torch.Tensor | None]
    det_bag_is_error: list[bool]


@torch.no_grad()
def prepare_sv_t2m_microbatch(
    adapter: MDMAdapter,
    items: list[TrainItem],
    *,
    rng: random.Random,
    gen: torch.Generator,
    temperature: float = 0.7,
    meter: ForwardMeter | None = None,
) -> PreparedMicroBatch:
    """Pass 1 (no_grad): generate multi-block on-policy drafts so L_rep sees imperfect context."""
    adapter.model.eval()  # type: ignore[attr-defined]
    device = adapter.device
    pad_id = adapter.tokens.pad_token_id
    mask_id = adapter.tokens.mask_token_id

    seqs_gold: list[list[int]] = []
    seqs_pass1_in: list[list[int]] = []
    pass1_mask_flags: list[list[bool]] = []  # positions masked during Pass 1 parallel draft
    target_repair_flags: list[list[bool]] = []  # faulty span(s) to wipe to [MASK] for L_rep
    det_spans: list[list[tuple[int, int]]] = []
    det_span_labels_raw: list[list[float] | None] = []
    det_bag_error: list[bool] = []

    for item in items:
        p_ids = item.prompt_ids
        p_len = len(p_ids)
        base_resp = item.gold_ids if item.gold_ids is not None else (item.draft_ids or [])
        r_len = len(base_resp)
        spans_abs = [(p_len + s, p_len + e) for (s, e) in item.spans]
        det_spans.append(spans_abs)

        if item.label_source in ("crb_ast", "counterfactual") and item.draft_ids is not None:
            # Already have an on-policy or CRB imperfect draft.
            draft = list(item.draft_ids)
            sp_lbls = list(item.span_labels or [0.0] * len(item.spans))
            seqs_gold.append(p_ids + base_resp)
            seqs_pass1_in.append(p_ids + draft)
            pass1_mask_flags.append([False] * (p_len + len(draft)))

            rep_flags = [False] * (p_len + len(draft))
            if item.gold_ids is not None and len(item.gold_ids) == len(draft):
                # Wipe faulty span(s) for L_rep while keeping imperfect context y_{\B_m}.
                for (s, e), lbl in zip(item.spans, sp_lbls):
                    if lbl >= 0.5:
                        for idx in range(p_len + s, p_len + e):
                            rep_flags[idx] = True
            target_repair_flags.append(rep_flags)
            det_span_labels_raw.append(sp_lbls)
            det_bag_error.append(any(v >= 0.5 for v in sp_lbls))

        elif item.label_source in ("clean", "ambiguous_fail") and item.draft_ids is not None:
            draft = list(item.draft_ids)
            seqs_gold.append(p_ids + (item.gold_ids if item.gold_ids is not None else draft))
            seqs_pass1_in.append(p_ids + draft)
            pass1_mask_flags.append([False] * (p_len + len(draft)))
            target_repair_flags.append([False] * (p_len + len(draft)))
            det_span_labels_raw.append(list(item.span_labels) if item.span_labels is not None else None)
            det_bag_error.append(item.label_source == "ambiguous_fail")

        else:
            # gold_ref: CRITICAL REQUIREMENT — mask >= 2 blocks in Pass 1 so context y_{\B_m} is
            # sampled on-policy (imperfect!) rather than 100%-clean gold tokens.
            n_sp = len(item.spans)
            n_mask_blocks = max(1, min(n_sp, max(2, rng.randint(2, max(2, n_sp // 2 + 1))))) if n_sp >= 2 else 1
            chosen_blocks = set(rng.sample(range(n_sp), k=n_mask_blocks))
            target_blk = rng.choice(sorted(chosen_blocks))

            p1_resp = list(base_resp)
            p1_flags = [False] * (p_len + r_len)
            rep_flags = [False] * (p_len + r_len)
            for b_idx in chosen_blocks:
                s, e = item.spans[b_idx]
                for idx in range(s, e):
                    p1_resp[idx] = mask_id
                    p1_flags[p_len + idx] = True
                    if b_idx == target_blk:
                        rep_flags[p_len + idx] = True

            seqs_gold.append(p_ids + base_resp)
            seqs_pass1_in.append(p_ids + p1_resp)
            pass1_mask_flags.append(p1_flags)
            target_repair_flags.append(rep_flags)
            det_span_labels_raw.append(None)  # Filled dynamically from Pass 1 errors vs gold!
            det_bag_error.append(False)

    bsz = len(items)
    max_len = max((len(s) for s in seqs_pass1_in), default=0)

    p1_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    gold_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    p1_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    rep_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)

    for b in range(bsz):
        l_seq = len(seqs_pass1_in[b])
        p1_ids[b, :l_seq] = torch.tensor(seqs_pass1_in[b], dtype=torch.long, device=device)
        gold_ids[b, :l_seq] = torch.tensor(seqs_gold[b], dtype=torch.long, device=device)
        attn[b, :l_seq] = True
        p1_mask[b, :l_seq] = torch.tensor(pass1_mask_flags[b], dtype=torch.bool, device=device)
        rep_mask[b, :l_seq] = torch.tensor(target_repair_flags[b], dtype=torch.bool, device=device)

    # Pass 1 no_grad parallel draft on masked gold_ref positions to synthesize imperfect y_draft.
    det_ids = p1_ids.clone()
    if p1_mask.any():
        h_p1 = adapter.forward_hidden(p1_ids, attention_mask=attn, meter=meter, tag="pass1_draft")
        logits_p1 = adapter.logits_at(h_p1, p1_mask)
        logits_p1 = mask_forbidden_logits(logits_p1, adapter.tokens.forbidden_output_ids)
        sampled, _ = sample_tokens_and_confidence(logits_p1, temperature=temperature, generator=gen)
        det_ids[p1_mask] = sampled

    # Compute exact span error labels for gold_ref items from Pass 1 parallel mismatches.
    det_span_labels: list[torch.Tensor | None] = []
    for b, item in enumerate(items):
        if det_span_labels_raw[b] is not None:
            det_span_labels.append(torch.tensor(det_span_labels_raw[b], dtype=torch.float32, device=device))
        elif item.label_source == "ambiguous_fail":
            det_span_labels.append(None)
        else:
            row_labels = []
            for s_abs, e_abs in det_spans[b]:
                mismatch = bool((det_ids[b, s_abs:e_abs] != gold_ids[b, s_abs:e_abs]).any().item())
                row_labels.append(1.0 if mismatch else 0.0)
            det_span_labels.append(torch.tensor(row_labels, dtype=torch.float32, device=device))

    # Build L_rep input: det_ids (imperfect on-policy draft context!) with target repair span(s) wiped to [MASK].
    rep_input_ids = det_ids.clone()
    rep_input_ids[rep_mask] = mask_id

    # Build L_mask regularization batch on clean/gold items (random mask rate t ~ U(0.15, 0.85)).
    mask_input_ids = gold_ids.clone()
    mask_loss_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    for b, item in enumerate(items):
        if item.gold_ids is None:
            continue
        p_len = len(item.prompt_ids)
        r_len = len(item.gold_ids)
        if r_len == 0:
            continue
        t_rate = rng.uniform(0.15, 0.85)
        rand_m = torch.rand((r_len,), generator=gen, device=gen.device).to(device) < t_rate
        if not rand_m.any():
            rand_m[rng.randrange(r_len)] = True
        mask_loss_mask[b, p_len : p_len + r_len] = rand_m
        mask_input_ids[b, p_len : p_len + r_len] = torch.where(
            rand_m,
            torch.full((r_len,), mask_id, dtype=torch.long, device=device),
            mask_input_ids[b, p_len : p_len + r_len],
        )

    return PreparedMicroBatch(
        rep_input_ids=rep_input_ids,
        rep_attn_mask=attn,
        rep_targets=gold_ids,
        rep_loss_mask=rep_mask,
        mask_input_ids=mask_input_ids,
        mask_attn_mask=attn,
        mask_targets=gold_ids,
        mask_loss_mask=mask_loss_mask,
        det_input_ids=det_ids,
        det_attn_mask=attn,
        det_spans=det_spans,
        det_span_labels=det_span_labels,
        det_bag_is_error=det_bag_error,
    )
