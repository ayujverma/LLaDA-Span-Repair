"""Tests for Stage 2 NFE-matched evaluation runner and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from sv_t2m.cli import main
from sv_t2m.data import BenchmarkExample, write_jsonl
from sv_t2m.eval import EvalConfig, evaluate_benchmark
from sv_t2m.models.tiny_mdm import build_tiny_adapter


class _CharTok:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b % 1000 for b in text.encode("utf-8")]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return bytes(i % 128 for i in ids).decode("ascii", errors="replace")


def test_evaluate_benchmark_runs_all_samplers_within_nfe_budget(tmp_path: Path) -> None:
    adapter = build_tiny_adapter(seed=0)
    tok = _CharTok()

    examples = [
        BenchmarkExample(
            example_id=f"cd/{i}",
            task="countdown",
            split="test",
            prompt="Numbers [2, 3, 4], target 10",
            reference_solution="2 * 3 + 4",
            metadata={"numbers": [2, 3, 4], "target": 10},
        )
        for i in range(3)
    ]

    cfg = EvalConfig(batch_size=2, max_prompt_tokens=32, max_new_tokens=16, span_len=8, block_length=8, remask_k=2)
    for sampler in ("ordinary", "remdm_conf", "span_t2m"):
        out_dir = tmp_path / sampler
        summary = evaluate_benchmark(
            adapter,
            tok,
            examples,
            sampler_name=sampler,
            budget=8,
            config=cfg,
            out_dir=out_dir,
        )
        assert summary["n_examples"] == 3
        assert summary["mean_realized_nfes"] <= 8.0
        assert (out_dir / "summary.json").is_file()
        preds = (out_dir / "predictions.jsonl").read_text().strip().splitlines()
        assert len(preds) == 3


def test_evaluate_benchmark_crb_in_place_mode(tmp_path: Path) -> None:
    adapter = build_tiny_adapter(seed=1)
    tok = _CharTok()
    ref = "def f(x):\n    return x + 1\n"
    buggy = "def f(x):\n    return x - 1\n"

    examples = [
        BenchmarkExample(
            example_id="crb/0",
            task="crb",
            split="test",
            prompt="Fix f(x)",
            reference_solution=ref,
            initial_draft=buggy,
            metadata={"entry_point": "f", "base_input": [[1], [2]], "plus_input": [], "is_clean": False, "bug_line": 2},
        ),
        BenchmarkExample(
            example_id="crb/1",
            task="crb",
            split="test",
            prompt="Check f(x)",
            reference_solution=ref,
            initial_draft=ref,
            metadata={"entry_point": "f", "base_input": [[1], [2]], "plus_input": [], "is_clean": True, "bug_line": None},
        ),
    ]
    cfg = EvalConfig(batch_size=2, max_prompt_tokens=32, max_new_tokens=32, span_len=8, block_length=None, remask_k=2)
    summary = evaluate_benchmark(adapter, tok, examples, sampler_name="span_t2m", budget=8, config=cfg)
    assert summary["crb_buggy_count"] == 1
    assert summary["clean_control_count"] == 1
    assert summary["crb_hit_at_1"] is not None
    assert summary["clean_damage_rate"] is not None

    # Long CRB clean control (> max_new_tokens) must NOT be truncated when max_draft_tokens is larger.
    long_clean = "def f(x):\n    " + "y = x + 1\n    " * 6 + "return y\n"
    ex_long_clean = [
        BenchmarkExample(
            example_id="crb/long_clean",
            task="crb",
            split="test",
            prompt="Check f(x)",
            reference_solution=long_clean,
            initial_draft=long_clean,
            metadata={"entry_point": "f", "base_input": [[1], [2]], "plus_input": [], "is_clean": True, "bug_line": None},
        )
    ]
    cfg_trunc_check = EvalConfig(batch_size=1, max_prompt_tokens=32, max_new_tokens=16, max_draft_tokens=256)
    ord_summary = evaluate_benchmark(adapter, tok, ex_long_clean, sampler_name="ordinary", budget=8, config=cfg_trunc_check)
    assert ord_summary["clean_damage_rate"] == 0.0
    assert ord_summary["mean_realized_nfes"] == 0.0


def test_cli_eval_baselines_smoke(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "eval_out"
    rows = [
        BenchmarkExample(
            example_id="gsm8k/test/0",
            task="gsm8k",
            split="test",
            prompt="2 + 2 = ?",
            reference_solution="4 #### 4",
            metadata={"gold_answer": "4"},
        )
    ]
    write_jsonl(data_dir / "gsm8k" / "test.jsonl", rows)

    rc = main(
        [
            "eval-baselines",
            "--backbone",
            "tiny",
            "--device",
            "cpu",
            "--data-dir",
            str(data_dir),
            "--tasks",
            "gsm8k",
            "--samplers",
            "ordinary,span_t2m",
            "--budgets",
            "8",
            "--max-new-tokens",
            "16",
            "--span-len",
            "8",
            "--block-length",
            "8",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summaries = json.loads((out_dir / "summaries.json").read_text())
    assert len(summaries) == 2
    assert all(s["mean_realized_nfes"] <= 8.0 for s in summaries)
