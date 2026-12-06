"""Tests for Countdown, GSM8K, Python sandbox, and CRB verifiers."""

from __future__ import annotations

from sv_t2m.data.schema import BenchmarkExample
from sv_t2m.eval.verifiers import (
    verify_countdown,
    verify_crb,
    verify_gsm8k,
    verify_python_code,
)


def test_verify_countdown_strict_ast_and_multiset() -> None:
    assert verify_countdown("Reasoning...\nAnswer: (10 - 2) * 3", [2, 3, 10, 5], 24).passed
    # Exact rational arithmetic (no float rounding error on 8 / (3 - 8/3) = 24)
    assert verify_countdown("Answer: 8 / (3 - 8 / 3)", [3, 3, 8, 8], 24).passed
    # Reuse number more times than allowed -> fail
    r_dup = verify_countdown("Answer: 3 * 8", [3, 8, 5], 24)
    assert r_dup.passed
    r_over = verify_countdown("Answer: 3 + 3 + 3", [3, 8], 9)
    assert not r_over.passed and r_over.reason == "multiset_mismatch"
    # Arbitrary Python / import injection rejected
    r_inj = verify_countdown("Answer: __import__('os').getpid()", [1, 2, 3], 1)
    assert not r_inj.passed and r_inj.reason == "invalid_ast"
    # Division by zero
    r_zero = verify_countdown("Answer: 10 / (5 - 5)", [10, 5, 5], 1)
    assert not r_zero.passed and r_zero.reason == "zero_division"


def test_verify_gsm8k_formats() -> None:
    assert verify_gsm8k("So total is 1,234.\n#### 1,234", "1234").passed
    assert verify_gsm8k("The answer is \\boxed{42.0}.", "42").passed
    assert not verify_gsm8k("Answer: 99", "42").passed
    assert verify_gsm8k("No numbers here", "42").reason == "parse_error"


def test_verify_python_code_sandbox_and_timeout() -> None:
    ref = "def square(x):\n    return x * x\n"
    inputs = [[0], [3], [-4]]

    ok_res = verify_python_code(
        "Here is the code:\n```python\ndef square(x):\n    return x ** 2\n```",
        entry_point="square",
        reference_code=ref,
        base_input=inputs,
    )
    assert ok_res.passed and ok_res.reason == "ok"

    bad_res = verify_python_code(
        "def square(x):\n    return x + 1\n",
        entry_point="square",
        reference_code=ref,
        base_input=inputs,
    )
    assert not bad_res.passed and bad_res.reason.startswith("wrong_answer")

    # Infinite loop must be killed cleanly within timeout
    loop_res = verify_python_code(
        "def square(x):\n    while True:\n        pass\n",
        entry_point="square",
        reference_code=ref,
        base_input=inputs,
        timeout_s=0.4,
    )
    assert not loop_res.passed and loop_res.reason == "timeout"

    # sys.exit inside generated code must not crash pytest process
    exit_res = verify_python_code(
        "import sys\ndef square(x):\n    sys.exit(0)\n",
        entry_point="square",
        reference_code=ref,
        base_input=inputs,
    )
    assert not exit_res.passed


def test_verify_crb_hit_at_1_and_clean_damage() -> None:
    ref = "def diff(a, b):\n    x = a - b\n    return x\n"
    buggy = "def diff(a, b):\n    x = a + b\n    return x\n"

    ex_buggy = BenchmarkExample(
        example_id="crb/0",
        task="crb",
        split="test",
        prompt="",
        reference_solution=ref,
        initial_draft=buggy,
        metadata={
            "entry_point": "diff",
            "base_input": [[5, 2], [1, 4]],
            "plus_input": [],
            "is_clean": False,
            "bug_line": 2,
        },
    )
    r_fixed = verify_crb(f"```python\n{ref}```", ex_buggy)
    assert r_fixed.passed and r_fixed.hit_at_1 is True

    # Rewriting unrelated lines instead of targeted fix shouldn't pass
    r_wrong = verify_crb(f"```python\n{buggy}```", ex_buggy)
    assert not r_wrong.passed and r_wrong.hit_at_1 is False

    ex_clean = BenchmarkExample(
        example_id="crb/clean",
        task="crb",
        split="test",
        prompt="",
        reference_solution=ref,
        initial_draft=ref,
        metadata={
            "entry_point": "diff",
            "base_input": [[5, 2], [1, 4]],
            "plus_input": [],
            "is_clean": True,
            "bug_line": None,
        },
    )
    r_clean_ok = verify_crb(ref, ex_clean)
    assert r_clean_ok.passed and r_clean_ok.clean_damaged is False
    r_clean_dmg = verify_crb(buggy, ex_clean)
    assert not r_clean_dmg.passed and r_clean_dmg.clean_damaged is True
