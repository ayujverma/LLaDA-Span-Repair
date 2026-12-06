"""Countdown (3-4 numbers -> target) deterministic benchmark generator.

Combinatorial inverse arithmetic search with zero prompt-solver shortcuts:
the prompt presents only the multiset of integers and the target value.
Train/val/test splits are strictly disjoint by (sorted(numbers), target).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .schema import BenchmarkExample

SMALL_POOL = tuple(range(1, 11)) * 2
LARGE_POOL = (25, 50, 75, 100)
ALL_POOL = SMALL_POOL + LARGE_POOL
OPS = ("+", "-", "*", "/")


@dataclass(frozen=True)
class _ExprNode:
    val: int
    expr: str


def _combine(a: _ExprNode, b: _ExprNode, op: str) -> _ExprNode | None:
    if op == "+":
        return _ExprNode(a.val + b.val, f"({a.expr} + {b.expr})")
    if op == "-":
        if a.val <= b.val:
            return None
        return _ExprNode(a.val - b.val, f"({a.expr} - {b.expr})")
    if op == "*":
        if a.val == 1 or b.val == 1:
            return None
        res = a.val * b.val
        if res > 2000:
            return None
        return _ExprNode(res, f"({a.expr} * {b.expr})")
    if op == "/":
        if b.val <= 1 or a.val % b.val != 0:
            return None
        return _ExprNode(a.val // b.val, f"({a.expr} / {b.expr})")
    raise ValueError(op)


def _sample_countdown_instance(
    rng: random.Random,
    *,
    num_count: int,
    min_target: int,
    max_target: int,
) -> tuple[list[int], int, str] | None:
    nums = rng.sample(ALL_POOL, num_count)
    nodes = [_ExprNode(n, str(n)) for n in nums]
    rng.shuffle(nodes)
    while len(nodes) > 1:
        b = nodes.pop()
        a = nodes.pop()
        op = rng.choice(OPS)
        combined = _combine(a, b, op)
        if combined is None:
            combined = _combine(b, a, op)
        if combined is None:
            # Fallback to addition if restricted op failed
            combined = _combine(a, b, "+")
        assert combined is not None
        nodes.append(combined)
        rng.shuffle(nodes)

    target = nodes[0].val
    expr = nodes[0].expr
    if expr.startswith("(") and expr.endswith(")"):
        expr = expr[1:-1]
    if not (min_target <= target <= max_target):
        return None
    if target in nums:
        return None
    return sorted(nums), target, expr


def format_countdown_prompt(numbers: list[int], target: int) -> str:
    nums_str = ", ".join(str(x) for x in numbers)
    return (
        f"Using the numbers [{nums_str}] (each at most once) and standard arithmetic "
        f"operations (+, -, *, /), write an expression that evaluates to {target}.\n"
        f"End your response with `Answer: <expression>`."
    )


def generate_countdown_splits(
    *,
    seed: int = 2026,
    n_train: int = 1000,
    n_val: int = 200,
    n_test: int = 300,
    min_target: int = 20,
    max_target: int = 999,
) -> dict[str, list[BenchmarkExample]]:
    """Generate split-disjoint 3-4 number Countdown tasks."""
    rng = random.Random(seed)
    seen_sigs: set[tuple[tuple[int, ...], int]] = set()
    splits: dict[str, list[BenchmarkExample]] = {"train": [], "val": [], "test": []}
    targets_by_split = [("train", n_train), ("val", n_val), ("test", n_test)]

    for split_name, needed in targets_by_split:
        items: list[BenchmarkExample] = []
        attempts = 0
        max_attempts = max(needed * 40, 2000)
        while len(items) < needed and attempts < max_attempts:
            attempts += 1
            num_count = 3 if (len(items) % 2 == 0) else 4
            sampled = _sample_countdown_instance(
                rng,
                num_count=num_count,
                min_target=min_target,
                max_target=max_target,
            )
            if sampled is None:
                continue
            nums_sorted, target, expr = sampled
            sig = (tuple(nums_sorted), target)
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            display_nums = list(nums_sorted)
            rng.shuffle(display_nums)
            idx = len(items)
            items.append(
                BenchmarkExample(
                    example_id=f"countdown/{split_name}/{idx}",
                    task="countdown",
                    split=split_name,
                    prompt=format_countdown_prompt(display_nums, target),
                    reference_solution=expr,
                    metadata={"numbers": display_nums, "target": target},
                )
            )
        if len(items) < needed:
            raise RuntimeError(f"Generated only {len(items)}/{needed} unique Countdown examples for {split_name}")
        splits[split_name] = items

    return splits
