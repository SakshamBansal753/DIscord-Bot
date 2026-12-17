"""Safe AST-validated expression, equation, and matrix parsing using SymPy."""

from __future__ import annotations

import ast
import re
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)


class MathInputError(ValueError):
    """Raised when a mathematical expression is invalid or unsafe."""


MAX_EXPRESSION_LENGTH = 400
MAX_EXPONENT = 10_000
MAX_MATRIX_DIM = 12

_FORBIDDEN_SUBSTRINGS = (
    "__",
    "import",
    "exec",
    "eval",
    "open",
    "lambda",
    "class",
    "def ",
    "os.",
    "sys.",
    ";",
)

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.UnaryOp,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.UAdd,
    ast.USub,
    ast.Tuple,
)

_SAFE_FUNCTIONS: dict[str, Any] = {
    "sin": sp.sin,
    "cos": sp.cos,
    "tan": sp.tan,
    "cot": sp.cot,
    "sec": sp.sec,
    "csc": sp.csc,
    "asin": sp.asin,
    "acos": sp.acos,
    "atan": sp.atan,
    "arcsin": sp.asin,
    "arccos": sp.acos,
    "arctan": sp.atan,
    "sinh": sp.sinh,
    "cosh": sp.cosh,
    "tanh": sp.tanh,
    "exp": sp.exp,
    "log": sp.log,
    "ln": sp.log,
    "sqrt": sp.sqrt,
    "cbrt": sp.cbrt,
    "abs": sp.Abs,
    "Abs": sp.Abs,
    "factorial": sp.factorial,
    "floor": sp.floor,
    "ceiling": sp.ceiling,
    "ceil": sp.ceiling,
    "gcd": sp.gcd,
    "lcm": sp.lcm,
    "binom": sp.binomial,
    "binomial": sp.binomial,
    "Rational": sp.Rational,
    "pi": sp.pi,
    "e": sp.E,
    "E": sp.E,
    "i": sp.I,
    "I": sp.I,
    "oo": sp.oo,
    "inf": sp.oo,
}

_SYMPY_GLOBAL_DICT: dict[str, Any] = {
    "__builtins__": {},
    "Add": sp.Add,
    "Mul": sp.Mul,
    "Pow": sp.Pow,
    "Symbol": sp.Symbol,
    "Integer": sp.Integer,
    "Float": sp.Float,
    "Rational": sp.Rational,
}

_TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

_VAR_NAME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9_]{0,15}$")


def validate_variable_name(name: str) -> sp.Symbol:
    """Validate and return a SymPy Symbol for a variable name."""
    cleaned = name.strip()
    if not _VAR_NAME_RE.match(cleaned) or cleaned in _SAFE_FUNCTIONS:
        raise MathInputError(
            f"Invalid variable name {name!r}. Use a short letter name like x, y, t, or n."
        )
    return sp.Symbol(cleaned)


def _precheck_raw_text(raw: str, *, allow_semicolon: bool = False) -> str:
    cleaned = raw.replace("\x00", "").strip()
    if not cleaned:
        raise MathInputError("Please enter a non-empty mathematical expression.")
    if len(cleaned) > MAX_EXPRESSION_LENGTH:
        raise MathInputError(
            f"Expression is too long ({len(cleaned)} chars; max {MAX_EXPRESSION_LENGTH})."
        )
    lowered = cleaned.lower()
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad == ";" and allow_semicolon:
            continue
        if bad in lowered:
            raise MathInputError("Expression contains disallowed syntax.")
    return cleaned


def _validate_ast(node: ast.AST) -> None:
    """Ensure parsed Python AST contains only safe mathematical operations."""
    for child in ast.walk(node):
        if not isinstance(child, _ALLOWED_AST_NODES):
            raise MathInputError(
                f"Unsupported syntax ({type(child).__name__}) in expression."
            )
        if isinstance(child, ast.Call):
            if not isinstance(child.func, ast.Name) or child.func.id not in _SAFE_FUNCTIONS:
                func_name = getattr(child.func, "id", "call")
                raise MathInputError(f"Unknown or disallowed function '{func_name}'.")
            if child.keywords:
                raise MathInputError("Keyword arguments are not supported in math expressions.")
            if child.func.id == "factorial" and child.args:
                arg0 = child.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, (int, float)):
                    if arg0.value < 0 or arg0.value > 500:
                        raise MathInputError("factorial() argument must be between 0 and 500.")
        if isinstance(child, ast.BinOp) and isinstance(child.op, ast.Pow):
            if isinstance(child.right, ast.BinOp) and isinstance(child.right.op, ast.Pow):
                raise MathInputError("Nested exponentiation chains like a**b**c are restricted.")
            if isinstance(child.right, ast.Constant) and isinstance(
                child.right.value, (int, float)
            ):
                if abs(child.right.value) > MAX_EXPONENT:
                    raise MathInputError(
                        f"Exponent exceeds safe limit ({MAX_EXPONENT})."
                    )
        if isinstance(child, ast.Constant):
            if not isinstance(child.value, (int, float)):
                raise MathInputError("Only numeric constants are allowed.")


def safe_parse_expr(raw: str, *, extra_symbols: tuple[str, ...] = ()) -> sp.Expr:
    """Safely parse a mathematical expression string into a SymPy expression."""
    cleaned = _precheck_raw_text(raw)

    local_dict = dict(_SAFE_FUNCTIONS)
    for sym_name in extra_symbols:
        sym = validate_variable_name(sym_name)
        local_dict[sym.name] = sym

    # Auto-register single-letter variable identifiers (except reserved ones).
    for token in set(re.findall(r"\b[a-zA-Z][a-zA-Z0-9_]{0,15}\b", cleaned)):
        if token not in local_dict:
            local_dict[token] = sp.Symbol(token)

    try:
        expr = parse_expr(
            cleaned,
            local_dict=local_dict,
            global_dict=_SYMPY_GLOBAL_DICT,
            transformations=_TRANSFORMATIONS,
            evaluate=False,
        )
    except Exception as exc:
        raise MathInputError(f"Could not parse expression: {exc}") from exc

    # Re-validate generated SymPy string as Python AST as defense-in-depth.
    try:
        tree = ast.parse(str(expr), mode="eval")
        _validate_ast(tree)
    except MathInputError:
        raise
    except Exception as exc:
        raise MathInputError(f"Invalid mathematical expression: {exc}") from exc

    return expr


def safe_parse_equation(raw: str, *, extra_symbols: tuple[str, ...] = ()) -> sp.Eq:
    """Parse 'lhs = rhs' or a single expression (assumed '= 0') into a SymPy Eq."""
    cleaned = _precheck_raw_text(raw)
    if "=" in cleaned:
        parts = cleaned.split("=")
        if len(parts) != 2:
            raise MathInputError("Equation must contain at most one '=' sign.")
        lhs = safe_parse_expr(parts[0], extra_symbols=extra_symbols)
        rhs = safe_parse_expr(parts[1], extra_symbols=extra_symbols)
        return sp.Eq(lhs, rhs)
    expr = safe_parse_expr(cleaned, extra_symbols=extra_symbols)
    return sp.Eq(expr, 0)


def safe_parse_matrix(raw: str) -> sp.Matrix:
    """Parse a matrix formatted like '[[1, 2], [3, 4]]' or '1, 2; 3, 4'."""
    cleaned = _precheck_raw_text(raw, allow_semicolon=True)
    rows: list[list[sp.Expr]] = []

    if cleaned.startswith("["):
        if not cleaned.endswith("]"):
            raise MathInputError("Matrix brackets are unbalanced.")
        inner = cleaned[1:-1].strip()
        row_matches = re.findall(r"\[([^\[\]]+)\]", inner)
        if not row_matches:
            raise MathInputError("Expected matrix rows like '[[1, 2], [3, 4]]'.")
        for row_str in row_matches:
            entries = [safe_parse_expr(cell) for cell in row_str.split(",") if cell.strip()]
            if not entries:
                raise MathInputError("Matrix rows cannot be empty.")
            rows.append(entries)
    else:
        for row_str in cleaned.split(";"):
            row_str = row_str.strip()
            if not row_str:
                continue
            sep = "," if "," in row_str else None
            cells = row_str.split(sep) if sep else row_str.split()
            entries = [safe_parse_expr(cell) for cell in cells if cell.strip()]
            if entries:
                rows.append(entries)

    if not rows:
        raise MathInputError("Could not parse any rows from matrix input.")
    width = len(rows[0])
    if any(len(r) != width for r in rows):
        raise MathInputError("All matrix rows must have the same number of columns.")
    if len(rows) > MAX_MATRIX_DIM or width > MAX_MATRIX_DIM:
        raise MathInputError(f"Matrix dimensions cannot exceed {MAX_MATRIX_DIM}x{MAX_MATRIX_DIM}.")

    return sp.Matrix(rows)
