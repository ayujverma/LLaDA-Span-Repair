"""Tests for Stage 4 corpus builder, Pass-1 imperfect context, sequential trainer, and train CLI."""

from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from sv_t2m.cli import main
from sv_t2m.data import BenchmarkExample, write_jsonl
from sv_t2m.detector import RolloutRecord, SpanDetectorConfig, SpanDetectorHead, write_rollouts
from sv_t2m.models.tiny_mdm import build_tiny_adapter
from sv_t2m.training import TrainConfig, build_training_corpus, prepare_sv_t2m_microbatch, train_model


class _CharTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 1000 for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(i % 128 for i in ids).decode("ascii", errors="replace")


def _make_sample_workspace(tmp_path: Path, tok: _CharTok) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    # CRB: same-length bug vs ref (operator swap '+' -> '-')
    ref_code = "def add1(x):\n    y = x + 1\n    return y\n"
    bug_code = "def add1(x):\n    y = x - 1\n    return y\n"
    bug_idx = bug_code.index("-")
    crb_rows = [
        BenchmarkExample(
            example_id="crb/bug",
            task="crb",
            split="train",
            prompt="Fix bug in add1.",
            reference_solution=ref_code,
            initial_draft=bug_code,
            metadata={"is_clean": False, "bug_char_span": [bug_idx, bug_idx + 1], "bug_line": 2},
        ),
        BenchmarkExample(
            example_id="crb/clean",
            task="crb",
            split="train",
            prompt="Fix bug in add1.",
            reference_solution=ref_code,
            initial_draft=ref_code,
            metadata={"is_clean": True},
        ),
    ]
    cd_rows = [
        BenchmarkExample(
            example_id=f"cd/{i}",
            task="countdown",
            split="train",
            prompt="Numbers [2, 3, 4], target 10",
            reference_solution="2 * 3 + 4",
            metadata={"numbers": [2, 3, 4], "target": 10},
        )
        for i in range(4)
    ]
    gsm_rows = [
        BenchmarkExample(
            example_id=f"gsm/{i}",
            task="gsm8k",
            split="train",
            prompt="If Alice has 3 apples and buys 2 more, how many?",
            reference_solution="3 + 2 = 5.\n#### 5",
        )
        for i in range(4)
    ]
    write_jsonl(data_dir / "crb" / "train.jsonl", crb_rows)
    write_jsonl(data_dir / "countdown" / "train.jsonl", cd_rows)
    write_jsonl(data_dir / "gsm8k" / "train.jsonl", gsm_rows)

    # Also build Stage 3 rollouts with counterfactual and ambiguous_fail
    p_ids = tok.encode("Solve 2+2")
    draft = tok.encode("The answer is 9999999999999999")
    repaired = tok.encode("The answer is 4444444444444444")
    spans = [(0, 16), (16, len(draft))]
    rollouts_path = tmp_path / "rollouts" / "train.jsonl"
    write_rollouts(
        rollouts_path,
        [
            RolloutRecord(
                example_id="gsm/cf0",
                task="gsm8k",
                split="train",
                prompt_ids=p_ids,
                draft_ids=draft,
                spans=spans,
                span_labels=[0.0, 1.0],
                token_labels=[0.0] * 16 + [1.0] * (len(draft) - 16),
                passed=False,
                reason="wrong_answer",
                label_source="counterfactual",
                repaired_span_idx=1,
                repaired_draft_ids=repaired,
            ),
            RolloutRecord(
                example_id="cd/amb0",
                task="countdown",
                split="train",
                prompt_ids=p_ids,
                draft_ids=draft,
                spans=spans,
                span_labels=None,
                token_labels=None,
                passed=False,
                reason="wrong_answer",
                label_source="ambiguous_fail",
            ),
        ],
    )
    return data_dir, rollouts_path


def test_build_corpus_and_pass1_imperfect_context(tmp_path: Path) -> None:
    tok = _CharTok()
    adapter = build_tiny_adapter(seed=0)
    data_dir, rollouts_path = _make_sample_workspace(tmp_path, tok)

    corpus = build_training_corpus(
        data_dir=data_dir,
        tokenizer=tok,
        rollouts_path=rollouts_path,
        tasks=("crb", "countdown", "gsm8k"),
        max_prompt_tokens=32,
        max_target_tokens=48,
        max_draft_tokens=64,
        span_len=8,
    )
    sources = {it.label_source for it in corpus}
    assert {"crb_ast", "clean", "gold_ref", "counterfactual", "ambiguous_fail"} <= sources

    # Inspect prepare_sv_t2m_microbatch on gold_ref + crb_ast + ambiguous_fail
    by_src = {}
    for it in corpus:
        by_src.setdefault(it.label_source, it)
    batch_items = [by_src["gsm_or_gold"] if "gsm_or_gold" in by_src else by_src["gold_ref"], by_src["crb_ast"], by_src["ambiguous_fail"]]

    gen = torch.Generator(device=adapter.device).manual_seed(0)
    prep = prepare_sv_t2m_microbatch(
        adapter,
        batch_items,
        rng=random.Random(0),
        gen=gen,
        temperature=0.7,
    )
    mask_id = adapter.tokens.mask_token_id
    # Row 0 (gold_ref with >=2 spans): L_rep masks target span, while other Pass-1 span(s) have imperfect tokens
    assert prep.rep_loss_mask[0].any()
    assert torch.equal(prep.rep_input_ids[0][prep.rep_loss_mask[0]], torch.full((int(prep.rep_loss_mask[0].sum()),), mask_id))
    # Row 1 (crb_ast): L_rep masks only faulty span tokens
    assert prep.rep_loss_mask[1].any()
    # Row 2 (ambiguous_fail): bag-only supervision (det_span_labels is None, det_bag_is_error is True)
    assert prep.det_span_labels[2] is None
    assert prep.det_bag_is_error[2] is True


def test_train_model_sv_t2m_cdlm_scope_and_warmstart(tmp_path: Path) -> None:
    tok = _CharTok()
    data_dir, rollouts_path = _make_sample_workspace(tmp_path, tok)
    corpus = build_training_corpus(
        data_dir=data_dir,
        tokenizer=tok,
        rollouts_path=rollouts_path,
        max_prompt_tokens=32,
        max_target_tokens=32,
        max_draft_tokens=64,
        span_len=8,
    )

    # Save a warm-start span head matching TinyMDM hidden_size
    probe_adapter = build_tiny_adapter(seed=0)
    init_head = SpanDetectorHead(SpanDetectorConfig(hidden_size=probe_adapter.hidden_size, mlp_hidden=16, pooling="mil"))
    init_head_path = tmp_path / "init_head.pt"
    torch.save({"config": init_head.config.__dict__, "state_dict": init_head.state_dict()}, init_head_path)

    for method in ("sv_t2m", "cdlm", "scope"):
        adapter = build_tiny_adapter(seed=0)
        out_dir = tmp_path / f"run_{method}"
        summary = train_model(
            adapter,
            corpus,
            config=TrainConfig(
                method=method,
                max_updates=2,
                micro_batch_size=3,
                grad_accum_steps=1,
                warmup_steps=1,
                ce_chunk_size=16,
                span_len=8,
                mlp_hidden=16,
                log_every=1,
                seed=0,
            ),
            out_dir=out_dir,
            init_span_head_path=init_head_path if method == "sv_t2m" else None,
        )
        assert summary["updates"] == 2
        ckpt = Path(summary["checkpoint_dir"])
        assert (ckpt / "tiny_model.pt").is_file()
        assert (ckpt / "train_config.json").is_file()
        assert (out_dir / "train_metrics.jsonl").is_file()
        if method == "sv_t2m":
            assert (ckpt / "span_detector.pt").is_file()
        else:
            assert not (ckpt / "span_detector.pt").exists()
        assert torch.isfinite(torch.tensor(summary["last_metrics"]["loss_rep"]))


def test_cli_train_and_eval_checkpoint_roundtrip(tmp_path: Path) -> None:
    tok = _CharTok()
    data_dir, rollouts_path = _make_sample_workspace(tmp_path, tok)
    # Create tiny test split as well
    write_jsonl(
        data_dir / "crb" / "test.jsonl",
        [
            BenchmarkExample(
                example_id="crb/t0",
                task="crb",
                split="test",
                prompt="Fix bug in add1.",
                reference_solution="def add1(x):\n    y = x + 1\n    return y\n",
                initial_draft="def add1(x):\n    y = x - 1\n    return y\n",
                metadata={
                    "is_clean": False,
                    "bug_line": 2,
                    "entry_point": "add1",
                    "test_code": "assert add1(2) == 3",
                },
            )
        ],
    )

    train_out = tmp_path / "train_sv"
    rc = main(
        [
            "train",
            "--method",
            "sv_t2m",
            "--backbone",
            "tiny",
            "--data-dir",
            str(data_dir),
            "--rollouts-path",
            str(rollouts_path),
            "--tasks",
            "crb,countdown",
            "--max-updates",
            "2",
            "--micro-batch-size",
            "2",
            "--grad-accum-steps",
            "1",
            "--span-len",
            "8",
            "--mlp-hidden",
            "16",
            "--max-prompt-tokens",
            "32",
            "--max-target-tokens",
            "32",
            "--max-draft-tokens",
            "64",
            "--device",
            "cpu",
            "--out-dir",
            str(train_out),
        ]
    )
    assert rc == 0
    ckpt_dir = train_out / "checkpoint"
    assert (ckpt_dir / "tiny_model.pt").is_file()
    assert (ckpt_dir / "span_detector.pt").is_file()

    eval_out = tmp_path / "eval_sv"
    rc2 = main(
        [
            "eval-baselines",
            "--backbone",
            "tiny",
            "--data-dir",
            str(data_dir),
            "--tasks",
            "crb",
            "--split",
            "test",
            "--samplers",
            "sv_t2m",
            "--budgets",
            "8",
            "--batch-size",
            "1",
            "--span-len",
            "8",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--device",
            "cpu",
            "--out-dir",
            str(eval_out),
        ]
    )
    assert rc2 == 0
    summaries = json.loads((eval_out / "summaries.json").read_text())
    assert len(summaries) == 1
    assert summaries[0]["sampler"] == "sv_t2m"
    assert summaries[0]["mean_realized_nfes"] <= 8.0
