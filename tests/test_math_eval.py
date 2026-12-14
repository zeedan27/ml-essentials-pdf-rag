"""Unit tests for the sandboxed Python AST arithmetic evaluator."""

from __future__ import annotations

import pytest

from src.math_eval import UnsafeExpressionError, evaluate_expression


def test_evaluate_valid_expressions() -> None:
    """Evaluates textbook arithmetic and whitelisted math functions accurately."""
    house = evaluate_expression("40 + 2.1 * 70 - 1.5 * 5")
    assert house.result == 179.5
    assert "179.5" in house.formatted_steps

    sigmoid = evaluate_expression("1 / (1 + exp(-0))")
    assert sigmoid.result == 0.5

    combo = evaluate_expression("sqrt(16) + log2(8)")
    assert combo.result == 7.0

    rounded = evaluate_expression("round(3.14159, 2)")
    assert rounded.result == 3.14

    large = evaluate_expression("1000000 + 1")
    assert large.result == 1000001.0
    assert large.formatted_steps == "1000000 + 1 = 1000001"

    fns = evaluate_expression("min(5, 2) + max(1, 3) + abs(-4) + pow(2, 3) + log10(100)")
    assert fns.result == 19.0


@pytest.mark.parametrize(
    "bad_expr",
    [
        "",
        "   ",
        "__import__('os').system('echo hi')",
        "open('secret.txt')",
        "9 ** 9 ** 9",
        "2 ** 1001",
        "(-2) ** 0.5",
        "round(3.14, 1.5)",
        "(lambda x: x)(1)",
        "x + 1",
        "True + 1",
        "1 / 0",
        " + ".join(["1"] * 160),
    ],
)
def test_evaluate_rejects_unsafe_or_invalid_expressions(bad_expr: str) -> None:
    """Rejects code injection, unbounded exponents, variables, bools, and oversized ASTs."""
    with pytest.raises(UnsafeExpressionError):
        evaluate_expression(bad_expr)
