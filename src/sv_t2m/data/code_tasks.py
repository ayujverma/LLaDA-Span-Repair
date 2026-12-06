"""HumanEval+, MBPP+, and execution-verified Code Revision Benchmark (CRB) builders."""

from __future__ import annotations

import ast
import gzip
import json
import random
from pathlib import Path
from typing import Callable

from .schema import BenchmarkExample

# Type-preserving operator swaps for CRB Op corruptions.
_BINOP_SWAPS: dict[type[ast.operator], tuple[str, ...]] = {
    ast.Add: ("-", "*"),
    ast.Sub: ("+",),
    ast.Mult: ("+", "//"),
    ast.FloorDiv: ("/", "*"),
    ast.Div: ("//", "*"),
    ast.Mod: ("//", "+"),
}
_CMP_SWAPS: dict[type[ast.cmpop], tuple[str, ...]] = {
    ast.Lt: ("<=", ">"),
    ast.LtE: ("<", ">="),
    ast.Gt: (">=", "<"),
    ast.GtE: (">", "<="),
    ast.Eq: ("!=",),
    ast.NotEq: ("==",),
}
_OP_SYM: dict[type[ast.AST], str] = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.FloorDiv: "//",
    ast.Mod: "%",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
}


def _open_jsonl_maybe_gz(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _format_humaneval_prompt(prompt: str, entry_point: str) -> str:
    return (
        f"Complete the following Python function `{entry_point}`. "
        f"Return valid Python code containing the complete function.\n\n```python\n{prompt.rstrip()}\n```"
    )


def _format_mbpp_prompt(instruction: str, entry_point: str, signature: str | None = None) -> str:
    sig_hint = f"\nUse signature: `{signature}`\n" if signature else f"\nDefine function `{entry_point}`.\n"
    return f"{instruction.strip()}{sig_hint}Return valid Python code inside a ```python``` block."


def _extract_signature_line(code: str, entry_point: str) -> str | None:
    for line in code.splitlines():
        s = line.strip()
        if s.startswith(f"def {entry_point}("):
            return s.rstrip(":")
    return None


def _build_full_reference_code(prompt_prefix: str, canonical_solution: str) -> str:
    if not prompt_prefix:
        return canonical_solution
    # HumanEval+ prompts end inside or right after the docstring before function body.
    return prompt_prefix + canonical_solution


def load_humaneval_plus_jsonl(path: Path, *, limit: int | None = None) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    with _open_jsonl_maybe_gz(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            task_id = str(raw["task_id"])
            raw_prompt = str(raw["prompt"])
            canonical = str(raw["canonical_solution"])
            entry_point = str(raw["entry_point"])
            full_ref = _build_full_reference_code(raw_prompt, canonical)
            examples.append(
                BenchmarkExample(
                    example_id=task_id,
                    task="humaneval_plus",
                    split="test",
                    prompt=_format_humaneval_prompt(raw_prompt, entry_point),
                    reference_solution=full_ref,
                    metadata={
                        "entry_point": entry_point,
                        "base_prompt": raw_prompt,
                        "base_input": raw.get("base_input", []),
                        "plus_input": raw.get("plus_input", []),
                        "atol": float(raw.get("atol", 1e-6)),
                    },
                )
            )
            if limit is not None and len(examples) >= limit:
                break
    return examples


def load_mbpp_plus_jsonl(path: Path, *, limit: int | None = None) -> list[BenchmarkExample]:
    examples: list[BenchmarkExample] = []
    with _open_jsonl_maybe_gz(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            task_id = str(raw["task_id"])
            instruction = str(raw["prompt"])
            canonical = str(raw["canonical_solution"])
            entry_point = str(raw["entry_point"])
            sig = _extract_signature_line(canonical, entry_point)
            examples.append(
                BenchmarkExample(
                    example_id=task_id,
                    task="mbpp_plus",
                    split="test",
                    prompt=_format_mbpp_prompt(instruction, entry_point, sig),
                    reference_solution=canonical,
                    metadata={
                        "entry_point": entry_point,
                        "base_prompt": "",
                        "base_input": raw.get("base_input", []),
                        "plus_input": raw.get("plus_input", []),
                        "atol": float(raw.get("atol", 1e-6)),
                    },
                )
            )
            if limit is not None and len(examples) >= limit:
                break
    return examples


def _line_col_to_offset(lines: list[str], lineno: int, col_offset: int) -> int:
    return sum(len(lines[i]) for i in range(lineno - 1)) + col_offset


def _candidate_ast_mutations(code: str) -> list[tuple[str, str, tuple[int, int], int]]:
    """Generate type-preserving (Op, Lit, Id) single-site mutations with exact char/line spans.

    Returns list of ``(mutated_code, category, (start_char, end_char), lineno_1based)``.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []

    lines = code.splitlines(keepends=True)
    candidates: list[tuple[str, str, tuple[int, int], int]] = []

    # Collect local variable names inside functions for Id swaps.
    func_vars: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            for arg in node.args.args:
                if arg.arg not in func_vars:
                    func_vars.append(arg.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id not in func_vars:
                func_vars.append(node.id)

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOP_SWAPS:
            if node.left.end_lineno is None or node.left.end_col_offset is None:
                continue
            if node.right.lineno is None or node.right.col_offset is None:
                continue
            left_end = _line_col_to_offset(lines, node.left.end_lineno, node.left.end_col_offset)
            right_start = _line_col_to_offset(lines, node.right.lineno, node.right.col_offset)
            sym = _OP_SYM[type(node.op)]
            rel_idx = code[left_end:right_start].find(sym)
            if rel_idx == -1:
                continue
            start = left_end + rel_idx
            end = start + len(sym)
            lineno = code[:start].count("\n") + 1
            for repl in _BINOP_SWAPS[type(node.op)]:
                mutated = code[:start] + repl + code[end:]
                candidates.append((mutated, "op", (start, start + len(repl)), lineno))

        elif isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _CMP_SWAPS:
            op = node.ops[0]
            if node.left.end_lineno is None or node.left.end_col_offset is None:
                continue
            c0 = node.comparators[0]
            left_end = _line_col_to_offset(lines, node.left.end_lineno, node.left.end_col_offset)
            right_start = _line_col_to_offset(lines, c0.lineno, c0.col_offset)
            sym = _OP_SYM[type(op)]
            rel_idx = code[left_end:right_start].find(sym)
            if rel_idx == -1:
                continue
            start = left_end + rel_idx
            end = start + len(sym)
            lineno = code[:start].count("\n") + 1
            for repl in _CMP_SWAPS[type(op)]:
                mutated = code[:start] + repl + code[end:]
                candidates.append((mutated, "op", (start, start + len(repl)), lineno))

        elif isinstance(node, ast.Constant) and node.end_lineno is not None and node.end_col_offset is not None:
            start = _line_col_to_offset(lines, node.lineno, node.col_offset)
            end = _line_col_to_offset(lines, node.end_lineno, node.end_col_offset)
            lineno = node.lineno
            val = node.value
            if isinstance(val, bool):
                repl = "False" if val else "True"
                candidates.append((code[:start] + repl + code[end:], "lit", (start, start + len(repl)), lineno))
            elif isinstance(val, int) and abs(val) < 1000:
                for delta in (1, -1):
                    repl = str(val + delta)
                    candidates.append((code[:start] + repl + code[end:], "lit", (start, start + len(repl)), lineno))

        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in func_vars:
            if node.end_lineno is None or node.end_col_offset is None:
                continue
            start = _line_col_to_offset(lines, node.lineno, node.col_offset)
            end = _line_col_to_offset(lines, node.end_lineno, node.end_col_offset)
            if code[start:end] != node.id:
                continue
            for alt in func_vars:
                if alt != node.id:
                    candidates.append((code[:start] + alt + code[end:], "id", (start, start + len(alt)), node.lineno))

    return candidates


def format_crb_prompt(instruction: str, draft_code: str, entry_point: str) -> str:
    return (
        f"Inspect the following Python implementation of `{entry_point}` for the task below. "
        "If there is a bug, fix ONLY the buggy code; if it is already correct, return it unchanged.\n\n"
        f"Task:\n{instruction.strip()}\n\n"
        f"Draft:\n```python\n{draft_code.rstrip()}\n```"
    )


def build_crb_examples(
    source_examples: list[BenchmarkExample],
    *,
    is_failing_fn: Callable[[str, BenchmarkExample], bool],
    seed: int = 2026,
    max_per_source: int = 1,
    include_clean_fraction: float = 0.2,
    split: str = "test",
) -> list[BenchmarkExample]:
    """Construct execution-verified CRB revision tasks (buggy Op/Id/Lit + clean controls)."""
    rng = random.Random(seed)
    out: list[BenchmarkExample] = []

    for src in source_examples:
        ref_code = src.reference_solution
        if not ref_code:
            continue
        entry_point = str(src.metadata["entry_point"])

        # Add clean control example for clean-draft damage evaluation.
        if rng.random() < include_clean_fraction:
            out.append(
                BenchmarkExample(
                    example_id=f"crb/{src.example_id}/clean",
                    task="crb",
                    split=split,
                    prompt=format_crb_prompt(src.prompt, ref_code, entry_point),
                    reference_solution=ref_code,
                    initial_draft=ref_code,
                    metadata={
                        **src.metadata,
                        "source_task": src.task,
                        "source_id": src.example_id,
                        "bug_category": "clean",
                        "is_clean": True,
                        "bug_char_span": None,
                        "bug_line": None,
                    },
                )
            )

        muts = _candidate_ast_mutations(ref_code)
        rng.shuffle(muts)
        accepted = 0
        # Balance across op / lit / id by keeping first failing per category up to max_per_source.
        for mutated_code, category, char_span, lineno in muts:
            if mutated_code == ref_code:
                continue
            if is_failing_fn(mutated_code, src):
                out.append(
                    BenchmarkExample(
                        example_id=f"crb/{src.example_id}/{category}/{accepted}",
                        task="crb",
                        split=split,
                        prompt=format_crb_prompt(src.prompt, mutated_code, entry_point),
                        reference_solution=ref_code,
                        initial_draft=mutated_code,
                        metadata={
                            **src.metadata,
                            "source_task": src.task,
                            "source_id": src.example_id,
                            "bug_category": category,
                            "is_clean": False,
                            "bug_char_span": list(char_span),
                            "bug_line": lineno,
                        },
                    )
                )
                accepted += 1
                if accepted >= max_per_source:
                    break

    return out
