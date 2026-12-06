"""Stage 3 Early Gate: train g_m & PRISM on on-policy rollouts and compare against raw token probs."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from ..env import synchronize
from ..meter import ForwardMeter
from ..models.contract import MDMAdapter
from ..sampling.common import mask_forbidden_logits
from .head import PRISMTokenProbe, SpanDetectorConfig, SpanDetectorHead
from .metrics import evaluate_detector_scores
from .rollouts import RolloutRecord


@dataclass(frozen=True)
class GateTrainConfig:
    batch_size: int = 4
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 5e-2
    mlp_hidden: int = 128
    pooling: str = "mil"
    dropout: float = 0.2
    mil_bag_weight: float = 0.5
    seed: int = 0


@dataclass
class ExtractedRolloutFeatures:
    record: RolloutRecord
    token_hidden: torch.Tensor  # [L_draft, D] CPU bfloat16/float32
    raw_span_mean_risk: list[float]
    raw_span_max_risk: list[float]


@torch.no_grad()
def extract_rollout_features(
    adapter: MDMAdapter,
    records: list[RolloutRecord],
    *,
    pooling: str = "mil",
    batch_size: int = 4,
) -> list[ExtractedRolloutFeatures]:
    """Run one no_grad pass per batch to cache token hidden states and raw output token risks."""
    adapter.model.eval()  # type: ignore[attr-defined]
    device = adapter.device
    pad_id = adapter.tokens.pad_token_id
    mask_id = adapter.tokens.mask_token_id
    meter = ForwardMeter()
    out: list[ExtractedRolloutFeatures] = []

    for start in range(0, len(records), batch_size):
        chunk = records[start : start + batch_size]
        seqs = [r.prompt_ids + r.draft_ids for r in chunk]
        max_len = max((len(s) for s in seqs), default=0)
        bsz = len(chunk)

        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)
        resp_mask = torch.zeros((bsz, max_len), dtype=torch.bool, device=device)

        for b, r in enumerate(chunk):
            p_len = len(r.prompt_ids)
            d_len = len(r.draft_ids)
            tot = p_len + d_len
            if tot > 0:
                input_ids[b, :tot] = torch.tensor(r.prompt_ids + r.draft_ids, dtype=torch.long, device=device)
                attn_mask[b, :tot] = True
            if d_len > 0:
                resp_mask[b, p_len:tot] = True

        hidden = adapter.forward_hidden(input_ids, attention_mask=attn_mask, meter=meter, tag="extract")

        token_risk = torch.zeros((bsz, max_len), dtype=torch.float32, device=device)
        if resp_mask.any():
            logits = adapter.logits_at(hidden, resp_mask).float()
            logits = mask_forbidden_logits(logits, adapter.tokens.forbidden_output_ids)
            probs = F.softmax(logits, dim=-1)
            chosen = input_ids[resp_mask]
            chosen_p = probs.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
            risks = torch.where(chosen == mask_id, torch.ones_like(chosen_p), 1.0 - chosen_p)
            token_risk[resp_mask] = risks

        synchronize(device)

        for b, r in enumerate(chunk):
            p_len = len(r.prompt_ids)
            d_len = len(r.draft_ids)
            draft_h = hidden[b, p_len : p_len + d_len, :]
            draft_r = token_risk[b, p_len : p_len + d_len]

            raw_means: list[float] = []
            raw_maxes: list[float] = []
            for s, e in r.spans:
                sl_r = draft_r[s:e]
                raw_means.append(float(sl_r.mean().item()))
                raw_maxes.append(float(sl_r.max().item()))

            out.append(
                ExtractedRolloutFeatures(
                    record=r,
                    token_hidden=draft_h.detach().cpu(),
                    raw_span_mean_risk=raw_means,
                    raw_span_max_risk=raw_maxes,
                )
            )

    return out


def _flatten_span_slices(feats: list[ExtractedRolloutFeatures]) -> tuple[list[torch.Tensor], torch.Tensor]:
    slices: list[torch.Tensor] = []
    labels: list[float] = []
    for f in feats:
        sp_lbs = f.record.span_labels or []
        for (s, e), y in zip(f.record.spans, sp_lbs):
            slices.append(f.token_hidden[s:e, :])
            labels.append(float(y))
    return slices, torch.tensor(labels, dtype=torch.float32)


def train_span_and_prism_probes(
    train_feats: list[ExtractedRolloutFeatures],
    *,
    hidden_size: int,
    cfg: GateTrainConfig,
    device: torch.device,
) -> tuple[SpanDetectorHead, PRISMTokenProbe]:
    """Train both SpanDetectorHead (g_m) and PRISMTokenProbe on labeled rollouts."""
    torch.manual_seed(cfg.seed)
    labeled = [f for f in train_feats if f.record.span_labels is not None and len(f.record.span_labels) > 0]
    if not labeled:
        raise ValueError("No rollouts with span_labels available for training")

    span_head = SpanDetectorHead(
        SpanDetectorConfig(
            hidden_size=hidden_size,
            mlp_hidden=cfg.mlp_hidden,
            pooling=cfg.pooling,
            dropout=cfg.dropout,
        )
    ).to(device=device, dtype=torch.float32)
    prism_probe = PRISMTokenProbe(hidden_size=hidden_size, mlp_hidden=cfg.mlp_hidden, pooling="max").to(
        device=device, dtype=torch.float32
    )

    opt_span = torch.optim.AdamW(span_head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    opt_prism = torch.optim.AdamW(prism_probe.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    span_slices, span_y_cpu = _flatten_span_slices(labeled)
    n_spans = len(span_slices)

    tok_labeled = [f for f in labeled if f.record.token_labels is not None and len(f.record.token_labels) > 0]
    all_tk_x = torch.cat([f.token_hidden.float() for f in tok_labeled], dim=0).to(device)
    all_tk_y = torch.tensor(
        [y for f in tok_labeled for y in (f.record.token_labels or [])],
        dtype=torch.float32,
        device=device,
    )

    ambiguous_failed = [
        f for f in train_feats if (not f.record.passed) and f.record.span_labels is None and len(f.record.spans) > 0
    ]

    span_head.train()
    prism_probe.train()
    for _epoch in range(cfg.epochs):
        perm_sp = torch.randperm(n_spans).tolist()
        for s in range(0, n_spans, 64):
            batch_idx = perm_sp[s : s + 64]
            batch_slices = [span_slices[i].to(device=device) for i in batch_idx]
            batch_y = span_y_cpu[batch_idx].to(device=device)
            opt_span.zero_grad(set_to_none=True)
            logits = span_head.forward_span_slices(batch_slices, [len(batch_slices)])[0]
            loss = F.binary_cross_entropy_with_logits(logits, batch_y, reduction="mean")
            loss.backward()
            opt_span.step()

        # MIL bag-level noisy-OR supervision on multi-span failed drafts (label_source="ambiguous_fail"):
        # since the draft failed, P(>=1 span faulty) = 1 - prod_m (1 - g_m) -> 1.0.
        if ambiguous_failed and cfg.mil_bag_weight > 0.0:
            perm_bag = torch.randperm(len(ambiguous_failed)).tolist()
            for s in range(0, len(perm_bag), 16):
                bag_items = [ambiguous_failed[i] for i in perm_bag[s : s + 16]]
                bag_slices: list[torch.Tensor] = []
                bag_counts: list[int] = []
                for f in bag_items:
                    tk = f.token_hidden.to(device=device)
                    for a, b in f.record.spans:
                        bag_slices.append(tk[a:b, :])
                    bag_counts.append(len(f.record.spans))
                opt_span.zero_grad(set_to_none=True)
                per_row_logits = span_head.forward_span_slices(bag_slices, bag_counts)
                bag_losses = []
                for row_logits in per_row_logits:
                    log_all_clean = F.logsigmoid(-row_logits).sum()
                    p_err = (-torch.expm1(log_all_clean)).clamp(1e-6, 1.0 - 1e-6)
                    bag_losses.append(-torch.log(p_err))
                bag_loss = cfg.mil_bag_weight * torch.stack(bag_losses).mean()
                bag_loss.backward()
                opt_span.step()

        perm_tk = torch.randperm(all_tk_x.shape[0], device=device)
        for s in range(0, all_tk_x.shape[0], 512):
            idx = perm_tk[s : s + 512]
            opt_prism.zero_grad(set_to_none=True)
            t_logits = prism_probe.forward_token_logits(all_tk_x[idx])
            t_loss = F.binary_cross_entropy_with_logits(t_logits, all_tk_y[idx], reduction="mean")
            t_loss.backward()
            opt_prism.step()

    span_head.eval()
    prism_probe.eval()
    return span_head, prism_probe


@torch.no_grad()
def evaluate_probes_on_features(
    feats: list[ExtractedRolloutFeatures],
    span_head: SpanDetectorHead,
    prism_probe: PRISMTokenProbe,
    device: torch.device,
) -> dict[str, dict]:
    """Compare raw token probs, PRISM token probe, and g_m span head on held-out features."""
    if not feats:
        return {}

    gm_scores: list[list[float]] = []
    prism_max_scores: list[list[float]] = []
    prism_mean_scores: list[list[float]] = []
    raw_mean_scores: list[list[float]] = []
    raw_max_scores: list[list[float]] = []
    span_labels: list[list[float] | None] = []
    draft_errors: list[float] = []

    for f in feats:
        tk_in = f.token_hidden.to(device=device)
        row_slices = [tk_in[s:e, :] for (s, e) in f.record.spans]
        if row_slices:
            gm_logits = span_head.forward_span_slices(row_slices, [len(row_slices)])[0]
            gm_p = torch.sigmoid(gm_logits).cpu().tolist()
        else:
            gm_p = []
        gm_scores.append([float(x) for x in gm_p])

        tk_p = torch.sigmoid(prism_probe.forward_token_logits(tk_in)).cpu()
        p_max, p_mean = [], []
        for s, e in f.record.spans:
            sl = tk_p[s:e]
            p_max.append(float(sl.max().item()) if sl.numel() else 0.0)
            p_mean.append(float(sl.mean().item()) if sl.numel() else 0.0)
        prism_max_scores.append(p_max)
        prism_mean_scores.append(p_mean)

        raw_mean_scores.append(list(f.raw_span_mean_risk))
        raw_max_scores.append(list(f.raw_span_max_risk))
        span_labels.append(f.record.span_labels)
        draft_errors.append(0.0 if f.record.passed else 1.0)

    return {
        "sv_t2m_gm": evaluate_detector_scores(gm_scores, span_labels, draft_errors),
        "prism_max": evaluate_detector_scores(prism_max_scores, span_labels, draft_errors),
        "prism_mean": evaluate_detector_scores(prism_mean_scores, span_labels, draft_errors),
        "raw_prob_max": evaluate_detector_scores(raw_max_scores, span_labels, draft_errors),
        "raw_prob_mean": evaluate_detector_scores(raw_mean_scores, span_labels, draft_errors),
    }


def _safe_best_metric(metrics_by_method: dict[str, dict], methods: tuple[str, ...], key: str) -> float | None:
    vals = [
        metrics_by_method[m].get(key)
        for m in methods
        if m in metrics_by_method and metrics_by_method[m].get(key) is not None
    ]
    if not vals:
        return None
    return float(max(vals))


def run_detector_gate(
    adapter: MDMAdapter,
    train_records: list[RolloutRecord],
    val_records: list[RolloutRecord],
    *,
    cfg: GateTrainConfig | None = None,
    out_dir: Path | None = None,
) -> dict:
    """Train g_m + PRISM on train rollouts and evaluate Stage 3 gate on held-out val rollouts."""
    gate_cfg = cfg or GateTrainConfig()
    device = adapter.device

    train_feats = extract_rollout_features(adapter, train_records, pooling=gate_cfg.pooling, batch_size=gate_cfg.batch_size)
    val_feats = extract_rollout_features(adapter, val_records, pooling=gate_cfg.pooling, batch_size=gate_cfg.batch_size)

    span_head, prism_probe = train_span_and_prism_probes(
        train_feats,
        hidden_size=adapter.hidden_size,
        cfg=gate_cfg,
        device=device,
    )

    from_scratch_val = [f for f in val_feats if f.record.task != "crb"]
    crb_val = [f for f in val_feats if f.record.task == "crb"]

    results: dict[str, dict] = {
        "all_val": evaluate_probes_on_features(val_feats, span_head, prism_probe, device),
    }
    if from_scratch_val:
        results["from_scratch_val"] = evaluate_probes_on_features(from_scratch_val, span_head, prism_probe, device)
    if crb_val:
        results["crb_val"] = evaluate_probes_on_features(crb_val, span_head, prism_probe, device)

    checks: dict[str, bool | None] = {}
    if "from_scratch_val" in results:
        fs = results["from_scratch_val"]
        gm_draft = fs["sv_t2m_gm"].get("draft_auroc_max")
        raw_draft = _safe_best_metric(fs, ("raw_prob_max", "raw_prob_mean"), "draft_auroc_max")
        prism_draft = _safe_best_metric(fs, ("prism_max", "prism_mean"), "draft_auroc_max")
        checks["gm_beats_raw_from_scratch_draft_auroc"] = (
            (gm_draft > raw_draft) if (gm_draft is not None and raw_draft is not None) else None
        )
        checks["gm_beats_prism_from_scratch_draft_auroc"] = (
            (gm_draft >= prism_draft) if (gm_draft is not None and prism_draft is not None) else None
        )

        gm_sp = fs["sv_t2m_gm"].get("span_auroc")
        raw_sp = _safe_best_metric(fs, ("raw_prob_max", "raw_prob_mean"), "span_auroc")
        prism_sp = _safe_best_metric(fs, ("prism_max", "prism_mean"), "span_auroc")
        checks["gm_beats_raw_from_scratch_span_auroc"] = (
            (gm_sp > raw_sp) if (gm_sp is not None and raw_sp is not None) else None
        )
        checks["gm_beats_prism_from_scratch_span_auroc"] = (
            (gm_sp >= prism_sp) if (gm_sp is not None and prism_sp is not None) else None
        )

    if "crb_val" in results:
        crb = results["crb_val"]
        gm_crb = crb["sv_t2m_gm"].get("span_auroc")
        raw_crb = _safe_best_metric(crb, ("raw_prob_max", "raw_prob_mean"), "span_auroc")
        checks["gm_beats_raw_crb_span_auroc"] = (
            (gm_crb > raw_crb) if (gm_crb is not None and raw_crb is not None) else None
        )

    active_checks = [v for v in checks.values() if v is not None]
    report = {
        "gate_passed": bool(active_checks) and all(active_checks),
        "checks": checks,
        "train_total": len(train_records),
        "train_labeled": sum(1 for r in train_records if r.span_labels is not None),
        "val_total": len(val_records),
        "results": results,
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"config": span_head.config.__dict__, "state_dict": span_head.state_dict()},
            out_dir / "span_detector.pt",
        )
        torch.save(
            {"hidden_size": adapter.hidden_size, "mlp_hidden": gate_cfg.mlp_hidden, "state_dict": prism_probe.state_dict()},
            out_dir / "prism_probe.pt",
        )
        (out_dir / "gate_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report
