"""Strict task verifiers (Countdown, GSM8K, HumanEval+, MBPP+, CRB)."""

from __future__ import annotations

import ast
import difflib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

from ..data.schema import BenchmarkExample

_ANSWER_LINE_RE = re.compile(r"(?:Answer|Final Answer)\s*:\s*(.+)", re.IGNORECASE)
_GSM8K_HASH_RE = re.compile(r"####\s*([-+]?[\d,]+(?:\.\d+)?)")
_BOXED_RE = re.compile(r"\\boxed\{([^}]+)\}")
_NUM_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    reason: str
    hit_at_1: bool | None = None
    clean_damaged: bool | None = None
    extracted: str | None = None


def _eval_countdown_ast(node: ast.AST, used_nums: list[int]) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval_countdown_ast(node.body, used_nums)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int) or node.value < 0:
            raise ValueError("only non-negative integer literals are allowed")
        used_nums.append(int(node.value))
        return Fraction(int(node.value), 1)
    if isinstance(node, ast.BinOp):
        left = _eval_countdown_ast(node.left, used_nums)
        right = _eval_countdown_ast(node.right, used_nums)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("division by zero")
            return left / right
        raise ValueError(f"unsupported operator: {type(node.op).__name__}")
    raise ValueError(f"disallowed AST node: {type(node).__name__}")


def _extract_countdown_expr(prediction: str) -> str | None:
    matches = _ANSWER_LINE_RE.findall(prediction)
    if matches:
        expr = matches[-1].strip()
    else:
        lines = [ln.strip() for ln in prediction.splitlines() if ln.strip()]
        if not lines:
            return None
        expr = lines[-1]
    if "=" in expr:
        expr = expr.split("=", 1)[0].strip()
    expr = expr.strip("`$. ")
    return expr or None


def verify_countdown(prediction: str, numbers: list[int], target: int) -> VerificationResult:
    """Verify a Countdown expression using exact Fraction arithmetic and multiset check."""
    expr = _extract_countdown_expr(prediction)
    if not expr:
        return VerificationResult(passed=False, reason="parse_error", extracted=None)
    try:
        tree = ast.parse(expr, mode="eval")
        used: list[int] = []
        val = _eval_countdown_ast(tree, used)
    except SyntaxError:
        return VerificationResult(passed=False, reason="syntax_error", extracted=expr)
    except ZeroDivisionError:
        return VerificationResult(passed=False, reason="zero_division", extracted=expr)
    except ValueError:
        return VerificationResult(passed=False, reason="invalid_ast", extracted=expr)

    if not used:
        return VerificationResult(passed=False, reason="no_numbers_used", extracted=expr)

    avail = Counter(int(n) for n in numbers)
    used_counts = Counter(used)
    for k, v in used_counts.items():
        if v > avail.get(k, 0):
            return VerificationResult(passed=False, reason="multiset_mismatch", extracted=expr)

    if val == Fraction(int(target), 1):
        return VerificationResult(passed=True, reason="ok", extracted=expr)
    return VerificationResult(passed=False, reason="wrong_answer", extracted=expr)


def _canonical_decimal(text: str) -> Decimal | None:
    cleaned = text.replace(",", "").strip().rstrip(".")
    try:
        return Decimal(cleaned)
    except (InvalidOperation, ValueError):
        return None


def extract_gsm8k_prediction(prediction: str) -> str | None:
    m_hash = _GSM8K_HASH_RE.findall(prediction)
    if m_hash:
        return m_hash[-1].replace(",", "").strip()
    m_box = _BOXED_RE.findall(prediction)
    if m_box:
        nums = _NUM_RE.findall(m_box[-1])
        if nums:
            return nums[-1].replace(",", "").strip()
    m_ans = _ANSWER_LINE_RE.findall(prediction)
    if m_ans:
        nums = _NUM_RE.findall(m_ans[-1])
        if nums:
            return nums[-1].replace(",", "").strip()
    all_nums = _NUM_RE.findall(prediction)
    if all_nums:
        return all_nums[-1].replace(",", "").strip()
    return None


def verify_gsm8k(prediction: str, gold_answer: str) -> VerificationResult:
    pred_str = extract_gsm8k_prediction(prediction)
    if pred_str is None:
        return VerificationResult(passed=False, reason="parse_error", extracted=None)
    pred_dec = _canonical_decimal(pred_str)
    gold_dec = _canonical_decimal(gold_answer)
    if pred_dec is None or gold_dec is None:
        return VerificationResult(passed=False, reason="parse_error", extracted=pred_str)
    if pred_dec == gold_dec:
        return VerificationResult(passed=True, reason="ok", extracted=pred_str)
    return VerificationResult(passed=False, reason="wrong_answer", extracted=pred_str)


def extract_python_code(prediction: str, entry_point: str | None = None) -> str:
    blocks = _CODE_FENCE_RE.findall(prediction)
    if blocks:
        if entry_point:
            for blk in blocks:
                if f"def {entry_point}" in blk:
                    return blk.strip("\n")
        return blocks[0].strip("\n")
    return prediction.strip("\n")


_SANDBOX_HARNESS = r"""
import copy
import json
import math
import resource
import sys

def _equal(a, b, atol):
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, float) or isinstance(b, float):
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            return False
        if math.isnan(a) and math.isnan(b):
            return True
        if math.isinf(a) or math.isinf(b):
            return a == b
        return abs(a - b) <= max(atol, 1e-9)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_equal(x, y, atol) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_equal(a[k], b[k], atol) for k in a)
    return a == b

def main():
    payload = json.loads(sys.stdin.read())
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (payload["cpu_limit"], payload["cpu_limit"]))
    except Exception:
        pass

    cand_ns = {}
    ref_ns = {}
    try:
        exec(compile(payload["candidate_code"], "<candidate>", "exec"), cand_ns)
    except SyntaxError as exc:
        print(json.dumps({"passed": False, "reason": f"syntax_error:{exc.msg}"}))
        return
    except Exception as exc:
        print(json.dumps({"passed": False, "reason": f"import_error:{type(exc).__name__}"}))
        return

    entry = payload["entry_point"]
    if entry not in cand_ns or not callable(cand_ns[entry]):
        print(json.dumps({"passed": False, "reason": "missing_function"}))
        return

    exec(compile(payload["reference_code"], "<reference>", "exec"), ref_ns)
    cand_fn = cand_ns[entry]
    ref_fn = ref_ns[entry]
    atol = float(payload.get("atol", 1e-6))

    for idx, args in enumerate(payload["inputs"]):
        try:
            expected = ref_fn(*copy.deepcopy(args))
            actual = cand_fn(*copy.deepcopy(args))
        except Exception as exc:
            print(json.dumps({"passed": False, "reason": f"runtime_error:{type(exc).__name__}@{idx}"}))
            return
        if not _equal(actual, expected, atol):
            print(json.dumps({"passed": False, "reason": f"wrong_answer@{idx}"}))
            return

    print(json.dumps({"passed": True, "reason": "ok"}))

if __name__ == "__main__":
    main()
"""


def verify_python_code(
    prediction: str,
    *,
    entry_point: str,
    reference_code: str,
    base_input: list,
    plus_input: list | None = None,
    base_prompt: str = "",
    atol: float = 1e-6,
    timeout_s: float = 5.0,
) -> VerificationResult:
    """Execute extracted Python code against base_input + plus_input in an isolated subprocess."""
    code = extract_python_code(prediction, entry_point=entry_point)
    if not code.strip():
        return VerificationResult(passed=False, reason="empty_output", extracted="")

    # If the completion omitted the signature/imports from base_prompt, prepend base_prompt.
    if base_prompt and f"def {entry_point}" not in code:
        candidate_code = base_prompt + code
    else:
        candidate_code = code

    all_inputs = list(base_input) + list(plus_input or [])
    if not all_inputs:
        return VerificationResult(passed=False, reason="no_test_inputs", extracted=code)

    payload = json.dumps(
        {
            "candidate_code": candidate_code,
            "reference_code": reference_code,
            "entry_point": entry_point,
            "inputs": all_inputs,
            "atol": atol,
            "cpu_limit": max(1, int(math.ceil(timeout_s))),
        }
    )

    clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"}
    with tempfile.TemporaryDirectory() as tmpdir:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _SANDBOX_HARNESS],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmpdir,
                env=clean_env,
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(passed=False, reason="timeout", extracted=code)

    if proc.returncode != 0:
        return VerificationResult(passed=False, reason=f"subprocess_exit_{proc.returncode}", extracted=code)

    last_line = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    try:
        res = json.loads(last_line)
    except json.JSONDecodeError:
        return VerificationResult(passed=False, reason="harness_parse_error", extracted=code)

    return VerificationResult(
        passed=bool(res.get("passed", False)),
        reason=str(res.get("reason", "unknown")),
        extracted=code,
    )


def compute_crb_localization_hit(initial_draft: str, candidate_code: str, bug_line: int | None) -> bool:
    """Return True if the candidate's primary edit touches ``bug_line`` without a full rewrite."""
    if bug_line is None:
        return False
    draft_lines = [ln.rstrip() for ln in initial_draft.splitlines()]
    cand_lines = [ln.rstrip() for ln in candidate_code.splitlines()]
    if not draft_lines:
        return False

    sm = difflib.SequenceMatcher(None, draft_lines, cand_lines)
    changed_indices: set[int] = set()
    first_hunk_hit = False
    saw_hunk = False

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            affected = {max(0, min(len(draft_lines) - 1, i1))}
        else:
            affected = set(range(i1, i2))
        if not saw_hunk:
            saw_hunk = True
            first_hunk_hit = (bug_line - 1) in affected
        changed_indices.update(affected)

    # Disallow full-file rewrites from claiming localization Hit@1.
    max_allowed_changed = max(3, len(draft_lines) // 2)
    return bool(first_hunk_hit and len(changed_indices) <= max_allowed_changed)


def verify_crb(prediction: str, example: BenchmarkExample, *, timeout_s: float = 5.0) -> VerificationResult:
    meta = example.metadata
    entry_point = str(meta["entry_point"])
    ref_code = example.reference_solution or ""
    initial_draft = example.initial_draft or ""
    is_clean = bool(meta.get("is_clean", False))
    bug_line = meta.get("bug_line")

    code_res = verify_python_code(
        prediction,
        entry_point=entry_point,
        reference_code=ref_code,
        base_input=list(meta.get("base_input", [])),
        plus_input=list(meta.get("plus_input", [])),
        base_prompt=str(meta.get("base_prompt", "")),
        atol=float(meta.get("atol", 1e-6)),
        timeout_s=timeout_s,
    )
    extracted = code_res.extracted or ""

    if is_clean:
        return VerificationResult(
            passed=code_res.passed,
            reason=code_res.reason,
            hit_at_1=None,
            clean_damaged=not code_res.passed,
            extracted=extracted,
        )

    hit = compute_crb_localization_hit(initial_draft, extracted, int(bug_line) if bug_line is not None else None)
    return VerificationResult(
        passed=code_res.passed,
        reason=code_res.reason,
        hit_at_1=hit,
        clean_damaged=None,
        extracted=extracted,
    )


def verify_example(prediction: str, example: BenchmarkExample, *, timeout_s: float = 5.0) -> VerificationResult:
    """Dispatch verification by benchmark task type (zero examples dropped from denominators)."""
    task = example.task
    if task == "countdown":
        return verify_countdown(
            prediction,
            numbers=[int(x) for x in example.metadata["numbers"]],
            target=int(example.metadata["target"]),
        )
    if task == "gsm8k":
        return verify_gsm8k(prediction, gold_answer=str(example.metadata["gold_answer"]))
    if task in ("humaneval_plus", "mbpp_plus"):
        return verify_python_code(
            prediction,
            entry_point=str(example.metadata["entry_point"]),
            reference_code=example.reference_solution or "",
            base_input=list(example.metadata.get("base_input", [])),
            plus_input=list(example.metadata.get("plus_input", [])),
            base_prompt=str(example.metadata.get("base_prompt", "")),
            atol=float(example.metadata.get("atol", 1e-6)),
            timeout_s=timeout_s,
        )
    if task == "crb":
        return verify_crb(prediction, example, timeout_s=timeout_s)
    raise ValueError(f"Unsupported task: {task!r}")
