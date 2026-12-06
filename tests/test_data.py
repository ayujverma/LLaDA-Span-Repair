"""Tests for Stage 2 dataset generators, loaders, CRB builder, and manifests."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

from sv_t2m.data import (
    generate_countdown_splits,
    load_gsm8k_jsonl,
    prepare_all_datasets,
    read_jsonl,
    sha256_file,
)
from sv_t2m.eval.verifiers import verify_countdown, verify_python_code


def test_countdown_splits_disjoint_and_all_reference_solutions_valid() -> None:
    splits = generate_countdown_splits(seed=42, n_train=30, n_val=10, n_test=10)
    assert len(splits["train"]) == 30
    assert len(splits["val"]) == 10
    assert len(splits["test"]) == 10

    seen_sigs: set[tuple[tuple[int, ...], int]] = set()
    for split_name, rows in splits.items():
        for ex in rows:
            nums = ex.metadata["numbers"]
            target = ex.metadata["target"]
            sig = (tuple(sorted(nums)), target)
            assert sig not in seen_sigs, f"leakage across splits: {sig}"
            seen_sigs.add(sig)
            assert ex.reference_solution is not None
            res = verify_countdown(f"Answer: {ex.reference_solution}", nums, target)
            assert res.passed, f"{split_name} ref failed: {ex.reference_solution} -> {res}"


def test_prepare_all_datasets_builds_crb_and_manifest(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "data"
    raw_dir.mkdir(parents=True)

    # Synthetic GSM8K train & test
    gsm_train = [
        {"question": f"What is {i} + {i+1}?", "answer": f"Sum is {2*i+1}. #### {2*i+1}"}
        for i in range(1, 15)
    ]
    gsm_test = [{"question": "What is 1,000 + 234?", "answer": "Total #### 1,234"}]
    (raw_dir / "gsm8k_train.jsonl").write_text("\n".join(json.dumps(r) for r in gsm_train) + "\n")
    (raw_dir / "gsm8k_test.jsonl").write_text("\n".join(json.dumps(r) for r in gsm_test) + "\n")

    # Synthetic HumanEval+ and MbppPlus
    he_rows = [
        {
            "task_id": "HumanEval/0",
            "prompt": "def add_pos(a: int, b: int) -> int:\n    \"\"\"Return a + b if a > 0 else b.\"\"\"\n",
            "canonical_solution": "    if a > 0:\n        return a + b\n    return b\n",
            "entry_point": "add_pos",
            "base_input": [[2, 3], [-1, 5], [0, 4]],
            "plus_input": [[10, -2]],
            "atol": 1e-6,
        }
    ]
    mbpp_rows = [
        {
            "task_id": "Mbpp/1",
            "prompt": "Write a python function to multiply two numbers and add 1.",
            "canonical_solution": "def mul_plus_one(x, y):\n    z = x * y\n    return z + 1\n",
            "entry_point": "mul_plus_one",
            "base_input": [[2, 3], [0, 5]],
            "plus_input": [[-2, 4]],
            "atol": 1e-6,
        }
    ]
    with gzip.open(raw_dir / "HumanEvalPlus.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in he_rows:
            fh.write(json.dumps(r) + "\n")
    with gzip.open(raw_dir / "MbppPlus.jsonl.gz", "wt", encoding="utf-8") as fh:
        for r in mbpp_rows:
            fh.write(json.dumps(r) + "\n")

    counts = prepare_all_datasets(
        raw_dir=raw_dir,
        out_dir=out_dir,
        seed=2026,
        crb_max_per_source=1,
        countdown_train=12,
        countdown_val=4,
        countdown_test=4,
    )
    assert counts["countdown/train"] == 12
    assert counts["gsm8k/test"] == 1
    assert counts["humaneval_plus/test"] == 1
    assert counts["mbpp_plus/test"] == 1
    assert counts["crb/train"] >= 1

    # Verify GSM8K gold parsing with commas
    gsm_loaded = load_gsm8k_jsonl(raw_dir / "gsm8k_test.jsonl", split="test")
    assert gsm_loaded[0].metadata["gold_answer"] == "1234"

    # Verify manifest SHA256 matches every file
    manifest = json.loads((out_dir / "manifest.json").read_text())
    for rel, info in manifest["files"].items():
        assert sha256_file(out_dir / rel) == info["sha256"]

    # Verify CRB buggy examples genuinely fail execution while reference passes
    crb_rows = read_jsonl(out_dir / "crb" / "train.jsonl")
    buggy_rows = [r for r in crb_rows if not r.metadata["is_clean"]]
    assert buggy_rows
    for b in buggy_rows:
        assert b.initial_draft is not None and b.reference_solution is not None
        bad = verify_python_code(
            b.initial_draft,
            entry_point=b.metadata["entry_point"],
            reference_code=b.reference_solution,
            base_input=b.metadata["base_input"],
            plus_input=b.metadata["plus_input"],
        )
        assert not bad.passed
