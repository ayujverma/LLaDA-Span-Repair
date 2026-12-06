"""Unified benchmark example schema and deterministic JSONL/manifest I/O."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class BenchmarkExample:
    """Single task instance across CRB, MBPP+, HumanEval+, Countdown, and GSM8K."""

    example_id: str
    task: str
    split: str
    prompt: str
    reference_solution: str | None = None
    initial_draft: str | None = None
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> BenchmarkExample:
        return cls(
            example_id=str(raw["example_id"]),
            task=str(raw["task"]),
            split=str(raw["split"]),
            prompt=str(raw["prompt"]),
            reference_solution=raw.get("reference_solution"),
            initial_draft=raw.get("initial_draft"),
            metadata=dict(raw.get("metadata") or {}),
        )


def write_jsonl(path: Path, rows: Iterable[BenchmarkExample]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row.to_dict(), sort_keys=True) + "\n")
            count += 1
    return count


def read_jsonl(path: Path, limit: int | None = None) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            examples.append(BenchmarkExample.from_dict(json.loads(line)))
            if limit is not None and len(examples) >= limit:
                break
    return examples


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(data_dir: Path, counts: dict[str, int]) -> Path:
    files = {}
    for p in sorted(data_dir.rglob("*.jsonl")):
        rel = str(p.relative_to(data_dir))
        files[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    manifest = {"counts": counts, "files": files}
    manifest_path = data_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path
