"""Tests for Stage 3 rollout collection, CRB span mapping, and Early Gate comparator."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from sv_t2m.cli import main
from sv_t2m.data import BenchmarkExample, write_jsonl
from sv_t2m.detector import (
    ExtractedRolloutFeatures,
    GateTrainConfig,
    RolloutConfig,
    RolloutRecord,
    collect_rollouts,
    evaluate_probes_on_features,
    map_bug_to_token_labels,
    read_rollouts,
    train_span_and_prism_probes,
    write_rollouts,
)
from sv_t2m.models.tiny_mdm import build_tiny_adapter


class _CharTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 1000 for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(i % 128 for i in ids).decode("ascii", errors="replace")


def test_map_bug_to_token_labels_char_span_and_line_fallback() -> None:
    tok = _CharTok()
    code = "def f(x):\n    return x - 1\n"
    ids = tok.encode(code)
    bug_idx = code.index("-")
    labels = map_bug_to_token_labels(code, ids, tok, bug_char_span=[bug_idx, bug_idx + 1], bug_line=2)
    assert sum(labels) == 1.0
    assert labels[bug_idx] == 1.0

    # Line fallback when bug_char_span is None
    labels_line = map_bug_to_token_labels(code, ids, tok, bug_char_span=None, bug_line=2)
    assert labels_line[bug_idx] == 1.0
    assert labels_line[0] == 0.0


def test_collect_rollouts_crb_and_counterfactual_roundtrip(tmp_path: Path) -> None:
    adapter = build_tiny_adapter(seed=0)
    tok = _CharTok()

    ref = "def f(x):\n    return x + 1\n"
    buggy = "def f(x):\n    return x - 1\n"
    examples = [
        BenchmarkExample(
            example_id="crb/0",
            task="crb",
            split="val",
            prompt="Fix f",
            reference_solution=ref,
            initial_draft=buggy,
            metadata={"entry_point": "f", "base_input": [[1], [2]], "plus_input": [], "is_clean": False, "bug_line": 2},
        ),
        BenchmarkExample(
            example_id="crb/1",
            task="crb",
            split="val",
            prompt="Check f",
            reference_solution=ref,
            initial_draft=ref,
            metadata={"entry_point": "f", "base_input": [[1], [2]], "plus_input": [], "is_clean": True, "bug_line": None},
        ),
        BenchmarkExample(
            example_id="cd/0",
            task="countdown",
            split="val",
            prompt="Numbers [2, 3], target 5",
            reference_solution="2 + 3",
            metadata={"numbers": [2, 3], "target": 5},
        ),
    ]
    cfg = RolloutConfig(
        batch_size=2,
        draft_nfes=4,
        max_prompt_tokens=32,
        max_new_tokens=16,
        span_len=8,
        block_length=8,
        counterfactual_regen_steps=2,
    )
    recs = collect_rollouts(adapter, tok, examples, config=cfg)
    assert len(recs) == 3
    assert recs[0].label_source == "crb_ast"
    assert recs[0].span_labels is not None and any(v == 1.0 for v in recs[0].span_labels)
    assert recs[1].label_source == "clean"
    assert recs[1].span_labels is not None and all(v == 0.0 for v in recs[1].span_labels)

    out_file = tmp_path / "val.jsonl"
    write_rollouts(out_file, recs)
    reloaded = read_rollouts(out_file)
    assert reloaded == recs


def test_span_head_beats_token_prism_on_coupled_span_error() -> None:
    """Coupled multi-token bug where single-token marginals are identical (0.5 AUROC) but span mean separates cleanly."""
    torch.manual_seed(0)
    d_model = 16
    span_len = 4
    n_spans = 4

    def make_dataset(n_drafts: int, seed: int) -> list[ExtractedRolloutFeatures]:
        g = torch.Generator().manual_seed(seed)
        feats: list[ExtractedRolloutFeatures] = []
        for idx in range(n_drafts):
            is_faulty_draft = (idx % 2 == 1)
            faulty_span = int(torch.randint(0, n_spans, (1,), generator=g).item()) if is_faulty_draft else -1

            tok_h = torch.randn((n_spans * span_len, d_model), generator=g) * 0.2
            span_labels = []
            tok_labels = []
            sp_feats = []
            raw_mean = []
            raw_max = []

            for m in range(n_spans):
                s, e = m * span_len, (m + 1) * span_len
                if m == faulty_span:
                    # Coupled pattern: half tokens +signal, half tokens -signal -> Wait:
                    # make token marginals indistinguishable (random sign per token), while
                    # ALL tokens in faulty span carry +1.5 on dim 0? No, make faulty span have
                    # token 0 = +2 on dim0, token 1 = -2 on dim0 (or orthogonal) vs clean zero-mean:
                    # Here: clean spans have random +-1 on dim 0 per token (balanced 50/50);
                    # faulty span has ALL tokens +1 on dim 0 -> single token +1 appears equally in clean & faulty!
                    tok_h[s:e, 0] = 1.5
                    span_labels.append(1.0)
                    tok_labels.extend([1.0] * span_len)
                    raw_mean.append(0.3)
                    raw_max.append(0.4)
                else:
                    # Clean spans still contain individual +1.5 tokens (so single-token PRISM sees +1.5 on clean tokens too!),
                    # balanced by -1.5 tokens so the SPAN MEAN is ~0.0!
                    tok_h[s, 0] = 1.5
                    tok_h[s + 1, 0] = -1.5
                    tok_h[s + 2, 0] = 1.5
                    tok_h[s + 3, 0] = -1.5
                    span_labels.append(0.0)
                    tok_labels.extend([0.0] * span_len)
                    raw_mean.append(0.3)
                    raw_max.append(0.4)

                sl = tok_h[s:e]
                sp_feats.append(torch.cat((sl.mean(dim=0), sl.max(dim=0).values), dim=-1))

            rec = RolloutRecord(
                example_id=f"syn/{idx}",
                task="countdown",
                split="val",
                prompt_ids=[1, 2],
                draft_ids=list(range(n_spans * span_len)),
                passed=not is_faulty_draft,
                reason="ok" if not is_faulty_draft else "wrong_answer",
                spans=[(m * span_len, (m + 1) * span_len) for m in range(n_spans)],
                span_labels=span_labels,
                token_labels=tok_labels,
                label_source="clean" if not is_faulty_draft else "counterfactual",
            )
            feats.append(
                ExtractedRolloutFeatures(
                    record=rec,
                    span_features=torch.stack(sp_feats, dim=0),
                    token_hidden=tok_h,
                    raw_span_mean_risk=raw_mean,
                    raw_span_max_risk=raw_max,
                )
            )
        return feats

    train_feats = make_dataset(80, seed=10)
    val_feats = make_dataset(60, seed=20)
    cfg = GateTrainConfig(epochs=25, lr=1e-2, mlp_hidden=32, pooling="mean_max", seed=0)
    span_head, prism_probe = train_span_and_prism_probes(
        train_feats, hidden_size=d_model, cfg=cfg, device=torch.device("cpu")
    )
    metrics = evaluate_probes_on_features(val_feats, span_head, prism_probe, device=torch.device("cpu"))

    assert metrics["sv_t2m_gm"]["span_auroc"] > 0.95
    assert metrics["sv_t2m_gm"]["span_hit_at_1"] > 0.95
    assert metrics["sv_t2m_gm"]["span_auroc"] > metrics["prism_max"]["span_auroc"]
    assert metrics["sv_t2m_gm"]["span_auroc"] > metrics["raw_prob_max"]["span_auroc"]


def test_cli_collect_rollouts_and_detector_gate_tiny(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    rollouts_dir = tmp_path / "rollouts"
    gate_dir = tmp_path / "gate"

    ref = "def f(x):\n    return x + 1\n"
    buggy = "def f(x):\n    return x - 1\n"
    rows = [
        BenchmarkExample(
            example_id="crb/0",
            task="crb",
            split="train",
            prompt="Fix f",
            reference_solution=ref,
            initial_draft=buggy,
            metadata={"entry_point": "f", "base_input": [[1]], "plus_input": [], "is_clean": False, "bug_line": 2},
        ),
        BenchmarkExample(
            example_id="crb/1",
            task="crb",
            split="train",
            prompt="Check f",
            reference_solution=ref,
            initial_draft=ref,
            metadata={"entry_point": "f", "base_input": [[1]], "plus_input": [], "is_clean": True, "bug_line": None},
        ),
    ]
    write_jsonl(data_dir / "crb" / "train.jsonl", rows)
    write_jsonl(data_dir / "crb" / "val.jsonl", rows)

    rc1 = main(
        [
            "collect-rollouts",
            "--backbone",
            "tiny",
            "--device",
            "cpu",
            "--data-dir",
            str(data_dir),
            "--tasks",
            "crb",
            "--splits",
            "train,val",
            "--span-len",
            "8",
            "--out-dir",
            str(rollouts_dir),
        ]
    )
    assert rc1 == 0
    rc2 = main(
        [
            "detector-gate",
            "--backbone",
            "tiny",
            "--device",
            "cpu",
            "--rollouts-dir",
            str(rollouts_dir),
            "--epochs",
            "3",
            "--mlp-hidden",
            "16",
            "--out-dir",
            str(gate_dir),
        ]
    )
    assert rc2 == 0
    rep = json.loads((gate_dir / "gate_report.json").read_text())
    assert "crb_val" in rep["results"]
    assert (gate_dir / "span_detector.pt").is_file()
    assert (gate_dir / "prism_probe.pt").is_file()
