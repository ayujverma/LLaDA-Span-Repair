"""GSM8K JSONL loader and canonical answer extraction."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .schema import BenchmarkExample

_HASH_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")


def extract_gsm8k_gold(answer_text: str) -> str:
    m = _HASH_RE.search(answer_text)
    if not m:
        raise ValueError(f"Could not find '#### <answer>' in GSM8K answer: {answer_text!r}")
    return m.group(1).replace(",", "").strip()


def format_gsm8k_prompt(question: str) -> str:
    return (
        f"{question.strip()}\n\n"
        "Solve step by step and end your final line with `#### <number>`."
    )


def load_gsm8k_jsonl(path: Path, *, split: str, limit: int | None = None) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            question = str(raw["question"])
            answer = str(raw["answer"])
            gold = extract_gsm8k_gold(answer)
            examples.append(
                BenchmarkExample(
                    example_id=f"gsm8k/{split}/{idx}",
                    task="gsm8k",
                    split=split,
                    prompt=format_gsm8k_prompt(question),
                    reference_solution=answer,
                    metadata={"question": question, "gold_answer": gold},
                )
            )
            if limit is not None and len(examples) >= limit:
                break
    return examples
