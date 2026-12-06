"""Offline dataset preparation for Countdown, GSM8K, HumanEval+, MBPP+, and CRB."""

from __future__ import annotations

import json
from pathlib import Path

from ..eval.verifiers import verify_python_code
from .code_tasks import build_crb_examples, load_humaneval_plus_jsonl, load_mbpp_plus_jsonl
from .countdown import generate_countdown_splits
from .gsm8k import load_gsm8k_jsonl
from .schema import BenchmarkExample, write_jsonl, write_manifest


def _crb_is_failing(mutated_code: str, src: BenchmarkExample) -> bool:
    res = verify_python_code(
        mutated_code,
        entry_point=str(src.metadata["entry_point"]),
        reference_code=src.reference_solution or "",
        base_input=list(src.metadata.get("base_input", [])),
        plus_input=list(src.metadata.get("plus_input", [])),
        base_prompt=str(src.metadata.get("base_prompt", "")),
        atol=float(src.metadata.get("atol", 1e-6)),
        timeout_s=3.0,
    )
    return not res.passed


def prepare_all_datasets(
    *,
    raw_dir: Path,
    out_dir: Path,
    seed: int = 2026,
    crb_max_per_source: int = 1,
    countdown_train: int = 1000,
    countdown_val: int = 200,
    countdown_test: int = 300,
) -> dict[str, int]:
    """Build deterministic JSONL splits and SHA256 manifest from raw benchmark files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    # 1. Countdown (3-4 numbers -> target)
    cd_splits = generate_countdown_splits(
        seed=seed,
        n_train=countdown_train,
        n_val=countdown_val,
        n_test=countdown_test,
    )
    for split_name, rows in cd_splits.items():
        n = write_jsonl(out_dir / "countdown" / f"{split_name}.jsonl", rows)
        counts[f"countdown/{split_name}"] = n

    # 2. GSM8K (if raw files exist)
    gsm_train_raw = raw_dir / "gsm8k_train.jsonl"
    gsm_test_raw = raw_dir / "gsm8k_test.jsonl"
    if gsm_train_raw.is_file():
        all_train = load_gsm8k_jsonl(gsm_train_raw, split="train")
        val_cut = min(500, max(1, len(all_train) // 10))
        train_rows = all_train[:-val_cut]
        val_rows = [
            BenchmarkExample(
                example_id=f"gsm8k/val/{i}",
                task=r.task,
                split="val",
                prompt=r.prompt,
                reference_solution=r.reference_solution,
                metadata=r.metadata,
            )
            for i, r in enumerate(all_train[-val_cut:])
        ]
        counts["gsm8k/train"] = write_jsonl(out_dir / "gsm8k" / "train.jsonl", train_rows)
        counts["gsm8k/val"] = write_jsonl(out_dir / "gsm8k" / "val.jsonl", val_rows)
    if gsm_test_raw.is_file():
        test_rows = load_gsm8k_jsonl(gsm_test_raw, split="test")
        counts["gsm8k/test"] = write_jsonl(out_dir / "gsm8k" / "test.jsonl", test_rows)

    # 3. HumanEval+ & MBPP+
    he_raw = raw_dir / "HumanEvalPlus.jsonl.gz"
    mbpp_raw = raw_dir / "MbppPlus.jsonl.gz"
    he_rows = load_humaneval_plus_jsonl(he_raw) if he_raw.is_file() else []
    mbpp_rows = load_mbpp_plus_jsonl(mbpp_raw) if mbpp_raw.is_file() else []

    if he_rows:
        counts["humaneval_plus/test"] = write_jsonl(out_dir / "humaneval_plus" / "test.jsonl", he_rows)
    if mbpp_rows:
        counts["mbpp_plus/test"] = write_jsonl(out_dir / "mbpp_plus" / "test.jsonl", mbpp_rows)

    # 4. CRB (disjoint train/val/test source partition across HumanEval+ & MBPP+)
    if he_rows or mbpp_rows:
        he_train = he_rows[:80]
        he_val = he_rows[80:100]
        he_test = he_rows[100:]

        mbpp_train = mbpp_rows[:220]
        mbpp_val = mbpp_rows[220:278]
        mbpp_test = mbpp_rows[278:]

        for split_name, src in (
            ("train", mbpp_train + he_train),
            ("val", mbpp_val + he_val),
            ("test", mbpp_test + he_test),
        ):
            if not src:
                continue
            crb_rows = build_crb_examples(
                src,
                is_failing_fn=_crb_is_failing,
                seed=seed + hash(split_name) % 1000,
                max_per_source=crb_max_per_source,
                split=split_name,
            )
            counts[f"crb/{split_name}"] = write_jsonl(out_dir / "crb" / f"{split_name}.jsonl", crb_rows)

    manifest_path = write_manifest(out_dir, counts)
    print(json.dumps({"out_dir": str(out_dir), "manifest": str(manifest_path), "counts": counts}, indent=2))
    return counts
