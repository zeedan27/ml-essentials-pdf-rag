"""Sandboxed Python AST arithmetic evaluator (never uses eval or exec)."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable

from src.schemas import MathResult

MAX_AST_NODES = 150
MAX_ABS_EXPONENT = 1000.0

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

def _safe_round(value: float, ndigits: float | None = None) -> float:
    """Round value, converting an integral ndigits float to int."""
    if ndigits is None:
        return float(round(value))
    if not ndigits.is_integer():
        raise UnsafeExpressionError("round() ndigits must be an integer.")
    return float(round(value, int(ndigits)))


_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "sqrt": math.sqrt,
    "exp": math.exp,
    "log": math.log,
    "log2": math.log2,
    "log10": math.log10,
    "abs": abs,
    "round": _safe_round,
    "min": min,
    "max": max,
    "pow": pow,
}


class UnsafeExpressionError(ValueError):
    """Raised when an arithmetic expression is malformed or violates sandbox rules."""


def _eval_node(node: ast.AST) -> float:
    """Recursively evaluate a validated AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise UnsafeExpressionError("Only numeric constants are permitted.")
        val = float(node.value)
        if not math.isfinite(val):
            raise UnsafeExpressionError("Non-finite numeric constant.")
        return val

    if isinstance(node, ast.UnaryOp):
        operand = _eval_node(node.operand)
        if isinstance(node.op, ast.UAdd):
            return +operand
        if isinstance(node.op, ast.USub):
            return -operand
        raise UnsafeExpressionError(f"Disallowed unary operator: {type(node.op).__name__}")

    if isinstance(node, ast.BinOp):
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_ABS_EXPONENT:
                raise UnsafeExpressionError(f"Exponent {right} exceeds limit {MAX_ABS_EXPONENT}.")
            try:
                res = float(left**right)
            except (OverflowError, ZeroDivisionError, ValueError, TypeError) as exc:
                raise UnsafeExpressionError(f"Power error: {exc}") from exc
            if not math.isfinite(res):
                raise UnsafeExpressionError("Non-finite power result.")
            return res

        fn = _BINARY_OPS.get(type(node.op))
        if fn is None:
            raise UnsafeExpressionError(f"Disallowed binary operator: {type(node.op).__name__}")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
            raise UnsafeExpressionError("Division by zero is not permitted.")
        res = float(fn(left, right))
        if not math.isfinite(res):
            raise UnsafeExpressionError("Non-finite arithmetic result.")
        return res

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise UnsafeExpressionError("Only direct calls to whitelisted math functions allowed.")
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None:
            raise UnsafeExpressionError(f"Disallowed function: {node.func.id}")
        args = [_eval_node(arg) for arg in node.args]
        if node.func.id == "pow" and len(args) >= 2 and abs(args[1]) > MAX_ABS_EXPONENT:
            raise UnsafeExpressionError(f"Exponent {args[1]} exceeds limit {MAX_ABS_EXPONENT}.")
        try:
            res = float(fn(*args))
        except (OverflowError, TypeError, ValueError, ZeroDivisionError) as exc:
            raise UnsafeExpressionError(f"Math function error: {exc}") from exc
        if not math.isfinite(res):
            raise UnsafeExpressionError("Non-finite math function result.")
        return res

    raise UnsafeExpressionError(f"Disallowed syntax node: {type(node).__name__}")


def evaluate_expression(expression: str) -> MathResult:
    """Safely evaluate a mathematical expression string using an AST sandbox."""
    cleaned = expression.strip()
    if not cleaned:
        raise UnsafeExpressionError("Expression must not be empty.")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid arithmetic syntax: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise UnsafeExpressionError(f"Expression AST exceeds {MAX_AST_NODES} nodes.")

    result = _eval_node(tree)
    formatted_val = str(int(result)) if result.is_integer() else f"{result:.12g}"
    return MathResult(
        expression=cleaned,
        result=result,
        formatted_steps=f"{cleaned} = {formatted_val}",
    )
