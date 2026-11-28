"""Deterministic tools agents can rely on (stdlib only, no model involved)."""
from __future__ import annotations

import ast
import operator
import re
from fractions import Fraction

MAX_EXPR_LEN = 200
MAX_EXPONENT = 1000
MAX_BITS = 16_700  # about 5000 decimal digits

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}


class ToolError(ValueError):
    pass


def _bits(f: Fraction) -> int:
    return max(f.numerator.bit_length(), f.denominator.bit_length())


def _eval(node) -> Fraction:
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        if isinstance(node.value, float) and (node.value != node.value or node.value in (float("inf"), float("-inf"))):
            raise ToolError("number out of range")
        return Fraction(str(node.value))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UN:
        return _UN[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
        a, b = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow):
            if b.denominator != 1 or abs(b) > MAX_EXPONENT:
                raise ToolError("exponent must be an integer with magnitude <= 1000")
            if a == 0 and b < 0:
                raise ToolError("division by zero")
            if abs(b) * _bits(a) > MAX_BITS:  # check BEFORE computing: nested powers can explode memory
                raise ToolError("result too large")
        elif isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
            raise ToolError("division by zero")
        r = _BIN[type(node.op)](a, b)
        if _bits(Fraction(r)) > MAX_BITS:
            raise ToolError("result too large")
        return Fraction(r)
    raise ToolError("only numbers and + - * / // % ** ( ) are allowed")


def safe_eval(expression: str) -> Fraction:
    """Exactly evaluate a plain arithmetic expression. Raises ToolError for anything else."""
    expr = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace(",", "")
    if not expr or len(expr) > MAX_EXPR_LEN:
        raise ToolError("empty or too long")
    try:
        return _eval(ast.parse(expr, mode="eval"))
    except SyntaxError as e:
        raise ToolError("not a valid arithmetic expression") from e
    except RecursionError as e:
        raise ToolError("expression too deeply nested") from e


def parse_number(text: str) -> tuple[Fraction, int]:
    """Parse a claimed value ('1,024', '$5.05', '11/12', '3.14') -> (value, decimals given)."""
    t = str(text).strip().replace(",", "").strip("$€£% ")
    if len(t) > 60 or not re.fullmatch(r"-?\d+(\.\d+)?(/\d+)?", t) or t.endswith("/0"):
        raise ToolError(f"not a number: {text!r}")
    decimals = len(t.split(".")[1]) if "." in t and "/" not in t else 0
    return Fraction(t), decimals


def check_claim(expression: str, claimed: str) -> dict:
    """Compare a claimed value with the exact result. Decimal claims match when correctly rounded."""
    out = {"expression": str(expression)[:MAX_EXPR_LEN], "claimed": str(claimed)[:50],
           "computed": None, "match": None, "error": None}
    try:
        value = safe_eval(str(expression))
        claim, decimals = parse_number(str(claimed))
    except (ToolError, ValueError, OverflowError, ZeroDivisionError, MemoryError) as e:  # never let a tool crash a request
        out["error"] = str(e)
        return out
    if _bits(value) > 3000:
        out["computed"] = "<very large number>"
    else:
        out["computed"] = str(value) if value.denominator == 1 else f"{float(value):.10g}"
    tol = Fraction(1, 2 * 10 ** decimals) if decimals and "/" not in str(claimed) else Fraction(0)
    out["match"] = abs(value - claim) <= tol
    return out
