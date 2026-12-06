"""Memory-safe sequential trainers for SV-T2M, CDLM, and SCOPE.

Enforces all 40 GB A100 invariants:
- Pass 1 runs in ``torch.no_grad()`` (no autograd graph held)
- Sequential ``.backward()`` for L_rep, L_mask, and L_det (never two simultaneous graphs)
- Sliced ``lm_head`` CE via ``adapter.sliced_masked_ce`` (never [B, L, V] logits)
- Unbiased CE and unbiased pooled BCE (no 1/|E| vs 1/|K| bias, no clean-token LM loss)
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F

from ..detector.head import SpanDetectorConfig, SpanDetectorHead, span_bce_loss
from ..env import memory_snapshot, synchronize
from ..meter import ForwardMeter
from ..models.contract import MDMAdapter
from ..sampling.spans import Span
from .data import TrainItem, prepare_sv_t2m_microbatch


@dataclass(frozen=True)
class TrainConfig:
    method: str = "sv_t2m"  # "sv_t2m", "cdlm", or "scope"
    max_updates: int = 300
    micro_batch_size: int = 4
    grad_accum_steps: int = 4
    lr: float = 1e-4
    head_lr: float = 5e-4
    weight_decay: float = 1e-2
    warmup_steps: int = 20
    grad_clip: float = 1.0
    w_rep: float = 1.0
    w_mask: float = 0.25
    w_det: float = 0.5
    mil_bag_weight: float = 0.25
    ce_chunk_size: int | None = 1024
    span_len: int = 16
    mlp_hidden: int = 128
    pooling: str = "mil"
    det_dropout: float = 0.2
    det_train_backbone: bool = True
    pass1_temperature: float = 0.7
    log_every: int = 10
    seed: int = 0

    def __post_init__(self) -> None:
        if self.method not in ("sv_t2m", "cdlm", "scope"):
            raise ValueError(f"Unsupported training method: {self.method!r}")
        if self.micro_batch_size <= 0 or self.grad_accum_steps <= 0:
            raise ValueError("micro_batch_size and grad_accum_steps must be positive")


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def _build_cdlm_microbatch(
    adapter: MDMAdapter,
    items: list[TrainItem],
    *,
    rng: random.Random,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build (corr_in, attn, targets, corr_loss_mask, reg_in, reg_loss_mask) for CDLM."""
    device = adapter.device
    pad_id = adapter.tokens.pad_token_id
    mask_id = adapter.tokens.mask_token_id
    vocab_limit = max(8, adapter.tokens.vocab_size - 8)

    seqs_in: list[list[int]] = []
    seqs_tgt: list[list[int]] = []
    corr_flags: list[list[bool]] = []
    reg_flags: list[list[bool]] = []
    seqs_reg: list[list[int]] = []

    for item in items:
        p_ids = item.prompt_ids
        p_len = len(p_ids)
        gold = item.gold_ids if item.gold_ids is not None else (item.draft_ids or [])
        r_len = len(gold)
        if r_len == 0:
            continue

        if item.draft_ids is not None and len(item.draft_ids) == r_len and item.token_labels is not None:
            corr_resp = list(item.draft_ids)
            c_flag = [v >= 0.5 for v in item.token_labels]
        else:
            # Visible token-level corruptions (10-20% of response tokens)
            corr_resp = list(gold)
            c_flag = [False] * r_len
            n_corr = max(1, int(round(0.15 * r_len)))
            for pos in rng.sample(range(r_len), k=min(n_corr, r_len)):
                rand_tok = rng.randrange(vocab_limit)
                if rand_tok == corr_resp[pos]:
                    rand_tok = (rand_tok + 1) % vocab_limit
                corr_resp[pos] = rand_tok
                c_flag[pos] = True

        # Standard L_mask regularization
        t_rate = rng.uniform(0.15, 0.85)
        reg_resp = list(gold)
        r_flag = [False] * r_len
        for pos in range(r_len):
            if rng.random() < t_rate:
                reg_resp[pos] = mask_id
                r_flag[pos] = True
        if not any(r_flag):
            pos = rng.randrange(r_len)
            reg_resp[pos] = mask_id
            r_flag[pos] = True

        seqs_in.append(p_ids + corr_resp)
        seqs_reg.append(p_ids + reg_resp)
        seqs_tgt.append(p_ids + gold)
        corr_flags.append(([False] * p_len) + c_flag)
        reg_flags.append(([False] * p_len) + r_flag)

    bsz = len(seqs_in)
    max_len = max((len(s) for s in seqs_in), default=0)
    corr_in = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    reg_in = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    targets = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    corr_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
    reg_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)

    for b in range(bsz):
        l_s = len(seqs_in[b])
        corr_in[b, :l_s] = torch.tensor(seqs_in[b], dtype=torch.long, device=device)
        reg_in[b, :l_s] = torch.tensor(seqs_reg[b], dtype=torch.long, device=device)
        targets[b, :l_s] = torch.tensor(seqs_tgt[b], dtype=torch.long, device=device)
        attn[b, :l_s] = True
        corr_mask[b, :l_s] = torch.tensor(corr_flags[b], dtype=torch.bool, device=device)
        reg_mask[b, :l_s] = torch.tensor(reg_flags[b], dtype=torch.bool, device=device)

    return corr_in, attn, targets, corr_mask, reg_in, reg_mask


@torch.no_grad()
def _build_scope_microbatch(
    adapter: MDMAdapter,
    items: list[TrainItem],
    *,
    rng: random.Random,
    gen: torch.Generator,
    temperature: float,
    meter: ForwardMeter,
):
    """SCOPE: self-conditioned on Pass-1 parallel prediction errors (supervises visible errors + masks)."""
    prep = prepare_sv_t2m_microbatch(
        adapter,
        items,
        rng=rng,
        gen=gen,
        temperature=temperature,
        meter=meter,
    )
    # In SCOPE, the input is the un-wiped imperfect draft det_input_ids, and supervision is on
    # tokens where det_input_ids != gold_targets (error tokens) within editable response positions.
    resp_valid = prep.det_attn_mask & (prep.det_input_ids != adapter.tokens.pad_token_id)
    # Build response mask from spans
    scope_mask = torch.zeros_like(prep.rep_loss_mask)
    for b, spans in enumerate(prep.det_spans):
        for s_abs, e_abs in spans:
            mismatch = prep.det_input_ids[b, s_abs:e_abs] != prep.rep_targets[b, s_abs:e_abs]
            scope_mask[b, s_abs:e_abs] = mismatch & resp_valid[b, s_abs:e_abs]
    return prep.det_input_ids, prep.det_attn_mask, prep.rep_targets, scope_mask, prep.mask_input_ids, prep.mask_loss_mask


def save_training_checkpoint(
    out_dir: Path,
    adapter: MDMAdapter,
    span_head: SpanDetectorHead | None,
    config: TrainConfig,
) -> Path:
    ckpt_dir = out_dir / "checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw_model = adapter.model

    # LLaDABackbone wraps HF/PEFT model at raw_model.model
    inner = getattr(raw_model, "model", raw_model)
    if hasattr(inner, "save_pretrained"):
        inner.save_pretrained(str(ckpt_dir / "adapter"))
    else:
        torch.save(inner.state_dict(), ckpt_dir / "tiny_model.pt")

    if span_head is not None:
        torch.save(
            {"config": span_head.config.__dict__, "state_dict": span_head.state_dict()},
            ckpt_dir / "span_detector.pt",
        )
    (ckpt_dir / "train_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
    return ckpt_dir


def train_model(
    adapter: MDMAdapter,
    corpus: list[TrainItem],
    *,
    config: TrainConfig,
    out_dir: Path,
    init_span_head_path: Path | None = None,
    progress_fn: Callable[[str], None] | None = None,
) -> dict:
    """Run memory-safe sequential training for SV-T2M, CDLM, or SCOPE."""
    if not corpus:
        raise ValueError("Training corpus must be non-empty")

    out_dir.mkdir(parents=True, exist_ok=True)
    device = adapter.device
    rng = random.Random(config.seed)
    torch.manual_seed(config.seed)
    gen = torch.Generator(device=device).manual_seed(config.seed)

    # Filter corpus to items usable by the selected method.
    if config.method in ("cdlm", "scope"):
        usable_corpus = [it for it in corpus if it.gold_ids is not None]
    else:
        usable_corpus = list(corpus)
    if not usable_corpus:
        raise ValueError(f"No usable training items for method={config.method!r}")

    span_head: SpanDetectorHead | None = None
    if config.method == "sv_t2m":
        if init_span_head_path is not None and init_span_head_path.is_file():
            ckpt = torch.load(init_span_head_path, map_location="cpu", weights_only=True)
            head_cfg = SpanDetectorConfig(**ckpt["config"])
            span_head = SpanDetectorHead(head_cfg).to(device=device, dtype=torch.float32)
            span_head.load_state_dict(ckpt["state_dict"])
        else:
            head_cfg = SpanDetectorConfig(
                hidden_size=adapter.hidden_size,
                mlp_hidden=config.mlp_hidden,
                pooling=config.pooling,
                dropout=config.det_dropout,
            )
            span_head = SpanDetectorHead(head_cfg).to(device=device, dtype=torch.float32)

    backbone_params = [p for p in adapter.model.parameters() if p.requires_grad]  # type: ignore[attr-defined]
    param_groups = [{"params": backbone_params, "lr": config.lr, "base_lr": config.lr}]
    if span_head is not None:
        head_params = list(span_head.parameters())
        param_groups.append({"params": head_params, "lr": config.head_lr, "base_lr": config.head_lr})
        all_trainable = backbone_params + head_params
    else:
        all_trainable = backbone_params

    optimizer = torch.optim.AdamW(param_groups, weight_decay=config.weight_decay)
    meter = ForwardMeter()
    metrics_path = out_dir / "train_metrics.jsonl"
    t0 = time.perf_counter()

    # Build shuffled index iterator
    order: list[int] = []
    cursor = 0

    def _next_microbatch() -> list[TrainItem]:
        nonlocal order, cursor
        if cursor + config.micro_batch_size > len(order):
            order = list(range(len(usable_corpus)))
            rng.shuffle(order)
            cursor = 0
        sel = order[cursor : cursor + config.micro_batch_size]
        cursor += config.micro_batch_size
        return [usable_corpus[i] for i in sel]

    last_metrics: dict = {}
    with metrics_path.open("w", encoding="utf-8") as metrics_fh:
        for update in range(config.max_updates):
            lr_mult = _cosine_lr_multiplier(update, config.max_updates, config.warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = pg["base_lr"] * lr_mult

            optimizer.zero_grad(set_to_none=True)
            acc_rep = 0.0
            acc_mask = 0.0
            acc_det = 0.0
            n_rep_tokens = 0
            n_mask_tokens = 0
            n_det_spans = 0

            for _micro in range(config.grad_accum_steps):
                batch_items = _next_microbatch()

                if config.method == "sv_t2m":
                    assert span_head is not None
                    # Pass 1: no_grad imperfect draft preparation
                    prep = prepare_sv_t2m_microbatch(
                        adapter,
                        batch_items,
                        rng=rng,
                        gen=gen,
                        temperature=config.pass1_temperature,
                        meter=meter,
                    )
                    adapter.model.train()  # type: ignore[attr-defined]
                    span_head.train()

                    # Graph A (sequential): L_rep ONLY on [MASK]ed faulty spans
                    if config.w_rep > 0.0 and prep.rep_loss_mask.any():
                        h_rep = adapter.forward_hidden(
                            prep.rep_input_ids, attention_mask=prep.rep_attn_mask, meter=meter, tag="train_rep"
                        )
                        l_rep = adapter.sliced_masked_ce(
                            h_rep,
                            prep.rep_targets,
                            prep.rep_loss_mask,
                            chunk_size=config.ce_chunk_size,
                        )
                        ((config.w_rep * l_rep) / config.grad_accum_steps).backward()
                        acc_rep += float(l_rep.detach().item()) / config.grad_accum_steps
                        n_rep_tokens += int(prep.rep_loss_mask.sum().item())
                        del h_rep, l_rep

                    # Graph B (sequential): L_mask regularization
                    if config.w_mask > 0.0 and prep.mask_loss_mask.any():
                        h_mask = adapter.forward_hidden(
                            prep.mask_input_ids, attention_mask=prep.mask_attn_mask, meter=meter, tag="train_mask"
                        )
                        l_mask = adapter.sliced_masked_ce(
                            h_mask,
                            prep.mask_targets,
                            prep.mask_loss_mask,
                            chunk_size=config.ce_chunk_size,
                        )
                        ((config.w_mask * l_mask) / config.grad_accum_steps).backward()
                        acc_mask += float(l_mask.detach().item()) / config.grad_accum_steps
                        n_mask_tokens += int(prep.mask_loss_mask.sum().item())
                        del h_mask, l_mask

                    # Graph C (sequential): L_det unbiased pooled BCE (zero lm_head gradient)
                    if config.w_det > 0.0:
                        if config.det_train_backbone:
                            h_det = adapter.forward_hidden(
                                prep.det_input_ids, attention_mask=prep.det_attn_mask, meter=meter, tag="train_det"
                            )
                        else:
                            with torch.no_grad():
                                h_det = adapter.forward_hidden(
                                    prep.det_input_ids, attention_mask=prep.det_attn_mask, meter=meter, tag="train_det"
                                )

                        labeled_logits: list[torch.Tensor] = []
                        labeled_targets: list[torch.Tensor] = []
                        bag_losses: list[torch.Tensor] = []

                        for b in range(len(batch_items)):
                            row_spans = [Span(b, s_abs, e_abs) for (s_abs, e_abs) in prep.det_spans[b]]
                            if not row_spans:
                                continue
                            row_logits = span_head.forward_logits(h_det[b : b + 1], [[Span(0, s_a, e_a) for s_a, e_a in prep.det_spans[b]]])[0]
                            lbl = prep.det_span_labels[b]
                            if lbl is not None and lbl.numel() == row_logits.numel():
                                labeled_logits.append(row_logits)
                                labeled_targets.append(lbl)
                                n_det_spans += int(lbl.numel())
                            elif prep.det_bag_is_error[b] and config.mil_bag_weight > 0.0:
                                log_all_clean = F.logsigmoid(-row_logits).sum()
                                p_err = (-torch.expm1(log_all_clean)).clamp(1e-6, 1.0 - 1e-6)
                                bag_losses.append(-torch.log(p_err))

                        if labeled_logits or bag_losses:
                            l_det = h_det.new_zeros((), dtype=torch.float32)
                            if labeled_logits:
                                l_det = l_det + span_bce_loss(labeled_logits, labeled_targets)
                            if bag_losses:
                                l_det = l_det + config.mil_bag_weight * torch.stack(bag_losses).mean()
                            ((config.w_det * l_det) / config.grad_accum_steps).backward()
                            acc_det += float(l_det.detach().item()) / config.grad_accum_steps
                            del l_det
                        del h_det

                elif config.method == "cdlm":
                    corr_in, attn, targets, corr_mask, reg_in, reg_mask = _build_cdlm_microbatch(
                        adapter, batch_items, rng=rng, gen=gen
                    )
                    adapter.model.train()  # type: ignore[attr-defined]
                    if corr_mask.any():
                        h_c = adapter.forward_hidden(corr_in, attention_mask=attn, meter=meter, tag="train_cdlm")
                        l_c = adapter.sliced_masked_ce(h_c, targets, corr_mask, chunk_size=config.ce_chunk_size)
                        ((config.w_rep * l_c) / config.grad_accum_steps).backward()
                        acc_rep += float(l_c.detach().item()) / config.grad_accum_steps
                        n_rep_tokens += int(corr_mask.sum().item())
                        del h_c, l_c

                    if config.w_mask > 0.0 and reg_mask.any():
                        h_m = adapter.forward_hidden(reg_in, attention_mask=attn, meter=meter, tag="train_mask")
                        l_m = adapter.sliced_masked_ce(h_m, targets, reg_mask, chunk_size=config.ce_chunk_size)
                        ((config.w_mask * l_m) / config.grad_accum_steps).backward()
                        acc_mask += float(l_m.detach().item()) / config.grad_accum_steps
                        n_mask_tokens += int(reg_mask.sum().item())
                        del h_m, l_m

                elif config.method == "scope":
                    sc_in, attn, targets, sc_mask, reg_in, reg_mask = _build_scope_microbatch(
                        adapter,
                        batch_items,
                        rng=rng,
                        gen=gen,
                        temperature=config.pass1_temperature,
                        meter=meter,
                    )
                    adapter.model.train()  # type: ignore[attr-defined]
                    if sc_mask.any():
                        h_s = adapter.forward_hidden(sc_in, attention_mask=attn, meter=meter, tag="train_scope")
                        l_s = adapter.sliced_masked_ce(h_s, targets, sc_mask, chunk_size=config.ce_chunk_size)
                        ((config.w_rep * l_s) / config.grad_accum_steps).backward()
                        acc_rep += float(l_s.detach().item()) / config.grad_accum_steps
                        n_rep_tokens += int(sc_mask.sum().item())
                        del h_s, l_s

                    if config.w_mask > 0.0 and reg_mask.any():
                        h_m = adapter.forward_hidden(reg_in, attention_mask=attn, meter=meter, tag="train_mask")
                        l_m = adapter.sliced_masked_ce(h_m, targets, reg_mask, chunk_size=config.ce_chunk_size)
                        ((config.w_mask * l_m) / config.grad_accum_steps).backward()
                        acc_mask += float(l_m.detach().item()) / config.grad_accum_steps
                        n_mask_tokens += int(reg_mask.sum().item())
                        del h_m, l_m

            grad_norm = float(torch.nn.utils.clip_grad_norm_(all_trainable, max_norm=config.grad_clip).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            rec = {
                "update": update + 1,
                "method": config.method,
                "lr": optimizer.param_groups[0]["lr"],
                "loss_rep": round(acc_rep, 5),
                "loss_mask": round(acc_mask, 5),
                "loss_det": round(acc_det, 5),
                "grad_norm": round(grad_norm, 4),
                "n_rep_tokens": n_rep_tokens,
                "n_mask_tokens": n_mask_tokens,
                "n_det_spans": n_det_spans,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            metrics_fh.write(json.dumps(rec) + "\n")
            last_metrics = rec
            if progress_fn is not None and ((update + 1) % config.log_every == 0 or update == 0 or update + 1 == config.max_updates):
                progress_fn(
                    f"[{config.method}] step {update+1}/{config.max_updates} "
                    f"rep={acc_rep:.3f} mask={acc_mask:.3f} det={acc_det:.3f} "
                    f"gnorm={grad_norm:.2f} elapsed={rec['elapsed_s']:.1f}s"
                )

    synchronize(device)
    ckpt_dir = save_training_checkpoint(out_dir, adapter, span_head, config)
    summary = {
        "method": config.method,
        "checkpoint_dir": str(ckpt_dir),
        "updates": config.max_updates,
        "corpus_size": len(usable_corpus),
        "last_metrics": last_metrics,
        "meter": meter.summary(),
        "memory": memory_snapshot(device),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
