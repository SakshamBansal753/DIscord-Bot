"""Deterministic mathematics engine powered by SymPy, NumPy, and Matplotlib."""

from __future__ import annotations

import io
import math
from dataclasses import dataclass
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sympy as sp

from discord_lab.modules.math_assistant.parser import (
    MathInputError,
    safe_parse_equation,
    safe_parse_expr,
    safe_parse_matrix,
    validate_variable_name,
)


@dataclass(frozen=True, slots=True)
class MathResult:
    """Deterministic mathematical calculation result with step-by-step trace."""

    operation: str
    input_expr: str
    exact_result: str
    approx_result: str | None = None
    steps: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serializable dict for orchestrator tool responses."""
        return {
            "operation": self.operation,
            "input": self.input_expr,
            "exact_result": self.exact_result,
            "approx_result": self.approx_result,
            "steps": list(self.steps),
        }


@dataclass(frozen=True, slots=True)
class PlotResult:
    """Generated PNG plot bytes and metadata."""

    png_bytes: bytes
    expression: str
    variable: str
    x_min: float
    x_max: float


def _approx_str(expr: sp.Basic) -> str | None:
    try:
        if getattr(expr, "free_symbols", set()):
            return None
        val = sp.N(expr, 12)
        if val.is_real is False and not val.has(sp.I):
            return None
        return str(val)
    except Exception:
        return None


def evaluate_expression(expression: str) -> MathResult:
    """Evaluate arithmetic, scientific, or symbolic expressions deterministically."""
    expr = safe_parse_expr(expression)
    evaluated = expr.doit()
    simplified = sp.simplify(evaluated)
    approx = _approx_str(simplified)

    steps = [f"Parsed expression: `{expr}`"]
    if str(evaluated) != str(expr):
        steps.append(f"Evaluated operations: `{evaluated}`")
    if str(simplified) != str(evaluated):
        steps.append(f"Simplified form: `{simplified}`")
    if approx is not None and approx != str(simplified):
        steps.append(f"Decimal approximation: `{approx}`")

    return MathResult(
        operation="evaluate",
        input_expr=str(expr),
        exact_result=str(simplified),
        approx_result=approx,
        steps=tuple(steps),
    )


def algebra_operation(
    operation: str,
    expression: str,
    variable: str = "x",
) -> MathResult:
    """Perform algebra operations: simplify, expand, factor, or solve."""
    op = operation.strip().lower()
    sym = validate_variable_name(variable)

    if op == "solve":
        eq = safe_parse_equation(expression, extra_symbols=(sym.name,))
        solutions = sp.solve(eq, sym)
        steps = [
            f"Equation: `{eq.lhs} = {eq.rhs}`",
            f"Normalized form: `({sp.simplify(eq.lhs - eq.rhs)}) = 0`",
            f"Solved for `{sym}`: `{solutions}`",
        ]
        exact = ", ".join(f"{sym} = {s}" for s in solutions) if solutions else "No solution"
        approx_vals = [a for s in solutions if (a := _approx_str(s)) is not None]
        approx = ", ".join(approx_vals) if approx_vals else None
        return MathResult("solve", f"{eq.lhs} = {eq.rhs}", exact, approx, tuple(steps))

    expr = safe_parse_expr(expression, extra_symbols=(sym.name,))
    if op == "simplify":
        result = sp.simplify(expr)
    elif op == "expand":
        result = sp.expand(expr)
    elif op == "factor":
        result = sp.factor(expr)
    else:
        raise MathInputError(
            f"Unknown algebra operation {operation!r}. Choose simplify, expand, factor, or solve."
        )

    steps = [f"Input: `{expr}`", f"Applied `{op}` -> `{result}`"]
    return MathResult(op, str(expr), str(result), _approx_str(result), tuple(steps))


def solve_system(equations: Sequence[str], variables: Sequence[str]) -> MathResult:
    """Solve a system of linear or nonlinear equations symbolically."""
    if not equations:
        raise MathInputError("Provide at least one equation.")
    if not variables:
        raise MathInputError("Provide at least one variable to solve for.")

    syms = [validate_variable_name(v) for v in variables]
    sym_names = tuple(s.name for s in syms)
    eqs = [safe_parse_equation(eq, extra_symbols=sym_names) for eq in equations]
    solutions = sp.solve(eqs, syms, dict=True)

    exact = str(solutions) if solutions else "No solution"
    steps = [f"Equations: {[f'{e.lhs} = {e.rhs}' for e in eqs]}", f"Variables: {syms}", f"Solutions: {exact}"]
    return MathResult("solve_system", "; ".join(equations), exact, None, tuple(steps))


def calculus_operation(
    operation: str,
    expression: str,
    variable: str = "x",
    *,
    order: int = 1,
    lower: str | None = None,
    upper: str | None = None,
    point: str | None = None,
) -> MathResult:
    """Compute derivatives, integrals, limits, or Taylor series with SymPy."""
    op = operation.strip().lower()
    sym = validate_variable_name(variable)
    expr = safe_parse_expr(expression, extra_symbols=(sym.name,))
    steps: list[str] = [f"Expression: `{expr}` with respect to `{sym}`"]

    if op == "diff":
        if not (1 <= order <= 6):
            raise MathInputError("Derivative order must be between 1 and 6.")
        current = expr
        for step_idx in range(1, order + 1):
            current = sp.diff(current, sym)
            steps.append(f"Derivative order {step_idx}: `{sp.simplify(current)}`")
        res = sp.simplify(current)
        return MathResult("diff", str(expr), str(res), _approx_str(res), tuple(steps))

    if op == "integrate":
        if lower is not None and upper is not None:
            lo = safe_parse_expr(lower)
            hi = safe_parse_expr(upper)
            antideriv = sp.integrate(expr, sym)
            res = sp.simplify(sp.integrate(expr, (sym, lo, hi)))
            steps.append(f"Antiderivative: `{antideriv}`")
            steps.append(f"Evaluated definite integral from `{lo}` to `{hi}`: `{res}`")
        else:
            res = sp.integrate(expr, sym)
            steps.append(f"Indefinite integral: `{res} + C`")
        return MathResult("integrate", str(expr), str(res), _approx_str(res), tuple(steps))

    if op == "limit":
        if point is None:
            raise MathInputError("Please specify a limit point (e.g. '0' or 'oo').")
        pt = safe_parse_expr(point)
        res = sp.limit(expr, sym, pt)
        steps.append(f"Computed limit as `{sym} -> {pt}`: `{res}`")
        return MathResult("limit", str(expr), str(res), _approx_str(res), tuple(steps))

    if op == "series":
        pt = safe_parse_expr(point) if point is not None else sp.Integer(0)
        if not (1 <= order <= 10):
            raise MathInputError("Series order must be between 1 and 10.")
        res = sp.series(expr, sym, pt, n=order + 1)
        steps.append(f"Taylor expansion around `{sym} = {pt}` up to order `{order}`")
        return MathResult("series", str(expr), str(res), None, tuple(steps))

    raise MathInputError(
        f"Unknown calculus operation {operation!r}. Choose diff, integrate, limit, or series."
    )


def matrix_operation(
    operation: str,
    matrix_a_raw: str,
    matrix_b_raw: str | None = None,
) -> MathResult:
    """Perform exact linear algebra and matrix operations using SymPy/NumPy."""
    op = operation.strip().lower()
    mat_a = safe_parse_matrix(matrix_a_raw)
    steps: list[str] = [f"Matrix A ({mat_a.rows}x{mat_a.cols}): `{mat_a.tolist()}`"]

    if op == "det":
        if not mat_a.is_square:
            raise MathInputError("Determinant requires a square matrix.")
        res = sp.simplify(mat_a.det())
        steps.append(f"Determinant: `{res}`")
        return MathResult("matrix_det", str(mat_a.tolist()), str(res), _approx_str(res), tuple(steps))

    if op == "inv":
        if not mat_a.is_square:
            raise MathInputError("Inverse requires a square matrix.")
        if mat_a.det() == 0:
            raise MathInputError("Matrix is singular (det = 0) and has no inverse.")
        inv = mat_a.inv()
        steps.append(f"det(A) = `{mat_a.det()}` != 0 -> invertible")
        return MathResult("matrix_inv", str(mat_a.tolist()), str(inv.tolist()), None, tuple(steps))

    if op == "transpose":
        t = mat_a.T
        return MathResult("matrix_transpose", str(mat_a.tolist()), str(t.tolist()), None, tuple(steps))

    if op == "rank":
        r = mat_a.rank()
        return MathResult("matrix_rank", str(mat_a.tolist()), str(r), str(r), tuple(steps))

    if op == "trace":
        if not mat_a.is_square:
            raise MathInputError("Trace requires a square matrix.")
        tr = sp.simplify(mat_a.trace())
        return MathResult("matrix_trace", str(mat_a.tolist()), str(tr), _approx_str(tr), tuple(steps))

    if op == "rref":
        rref_mat, pivots = mat_a.rref()
        steps.append(f"Pivot columns: `{pivots}`")
        return MathResult("matrix_rref", str(mat_a.tolist()), str(rref_mat.tolist()), None, tuple(steps))

    if op == "eigenvals":
        if not mat_a.is_square:
            raise MathInputError("Eigenvalues require a square matrix.")
        eigs = mat_a.eigenvals()
        return MathResult("matrix_eigenvals", str(mat_a.tolist()), str(eigs), None, tuple(steps))

    if op in {"add", "mul", "solve"}:
        if not matrix_b_raw:
            raise MathInputError(f"Operation '{op}' requires a second matrix/vector B.")
        mat_b = safe_parse_matrix(matrix_b_raw)
        steps.append(f"Matrix B ({mat_b.rows}x{mat_b.cols}): `{mat_b.tolist()}`")
        if op == "add":
            if mat_a.shape != mat_b.shape:
                raise MathInputError("Matrix addition requires matching dimensions.")
            res = mat_a + mat_b
        elif op == "mul":
            if mat_a.cols != mat_b.rows:
                raise MathInputError(
                    f"Cannot multiply {mat_a.rows}x{mat_a.cols} by {mat_b.rows}x{mat_b.cols}."
                )
            res = mat_a * mat_b
        else:
            if mat_a.rows != mat_b.rows:
                raise MathInputError("Linear system Ax = B requires A.rows == B.rows.")
            res = mat_a.LUsolve(mat_b)
        return MathResult(f"matrix_{op}", str(mat_a.tolist()), str(res.tolist()), None, tuple(steps))

    raise MathInputError(
        f"Unknown matrix operation {operation!r}. Choose det, inv, transpose, rank, trace, rref, eigenvals, add, mul, or solve."
    )


def probability_stats(
    operation: str,
    *,
    values: Sequence[float] | None = None,
    n: int | None = None,
    k: int | None = None,
    p: float | None = None,
    mean: float = 0.0,
    std: float = 1.0,
    x: float | None = None,
) -> dict[str, Any]:
    """Compute descriptive statistics and exact probability values via NumPy/math."""
    op = operation.strip().lower()

    if op == "describe":
        if not values:
            raise MathInputError("Provide a list of numeric values for statistics.")
        arr = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(arr)):
            raise MathInputError("All values must be finite numbers.")
        sample_std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        sample_var = float(np.var(arr, ddof=1)) if len(arr) > 1 else 0.0
        return {
            "operation": "describe",
            "count": int(arr.size),
            "sum": float(np.sum(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "pop_variance": float(np.var(arr, ddof=0)),
            "pop_std": float(np.std(arr, ddof=0)),
            "sample_variance": sample_var,
            "sample_std": sample_std,
            "q25": float(np.percentile(arr, 25)),
            "q75": float(np.percentile(arr, 75)),
        }

    if op in {"ncr", "npr", "binomial"}:
        if n is None or k is None or n < 0 or k < 0 or k > n or n > 1000:
            raise MathInputError("Requires integers 0 <= k <= n <= 1000.")
        if op == "ncr":
            val = math.comb(n, k)
            return {"operation": "ncr", "n": n, "k": k, "result": val}
        if op == "npr":
            val = math.perm(n, k)
            return {"operation": "npr", "n": n, "k": k, "result": val}
        if p is None or not (0.0 <= p <= 1.0):
            raise MathInputError("Binomial probability requires 0.0 <= p <= 1.0.")
        pmf = math.comb(n, k) * (p**k) * ((1.0 - p) ** (n - k))
        cdf = sum(
            math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i))
            for i in range(k + 1)
        )
        return {
            "operation": "binomial",
            "n": n,
            "k": k,
            "p": p,
            "P(X=k)": pmf,
            "P(X<=k)": cdf,
        }

    if op == "normal":
        if x is None or std <= 0:
            raise MathInputError("Normal distribution requires x and std > 0.")
        z = (x - mean) / std
        pdf = math.exp(-0.5 * z * z) / (std * math.sqrt(2.0 * math.pi))
        cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
        return {
            "operation": "normal",
            "x": x,
            "mean": mean,
            "std": std,
            "z_score": z,
            "pdf": pdf,
            "cdf": cdf,
        }

    raise MathInputError(
        f"Unknown stats/probability operation {operation!r}. Choose describe, ncr, npr, binomial, or normal."
    )


def plot_function_png(
    expression: str,
    variable: str = "x",
    *,
    x_min: float = -10.0,
    x_max: float = 10.0,
    points: int = 800,
) -> PlotResult:
    """Render a 2D plot of y = f(x) to PNG bytes using NumPy and Matplotlib."""
    if not (math.isfinite(x_min) and math.isfinite(x_max)) or x_min >= x_max:
        raise MathInputError("x_min must be less than x_max and finite.")
    if abs(x_max - x_min) > 1e6:
        raise MathInputError("Plot x-range is too wide.")

    sym = validate_variable_name(variable)
    expr = safe_parse_expr(expression, extra_symbols=(sym.name,))
    extra_syms = expr.free_symbols - {sym}
    if extra_syms:
        names = ", ".join(sorted(s.name for s in extra_syms))
        raise MathInputError(f"Plot supports one variable ({sym.name}); found extra: {names}.")

    fn = sp.lambdify(sym, expr, modules=["numpy"])
    xs = np.linspace(x_min, x_max, points)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ys = fn(xs)
    ys = np.asarray(ys, dtype=float)
    if ys.ndim == 0:
        ys = np.full_like(xs, float(ys))
    ys = np.where(np.isfinite(ys) & (np.abs(ys) < 1e6), ys, np.nan)

    # Break lines across large vertical asymptote jumps.
    diffs = np.abs(np.diff(ys))
    jump_indices = np.where(diffs > 50.0)[0]
    for idx in jump_indices:
        ys[idx + 1] = np.nan

    if np.all(np.isnan(ys)):
        raise MathInputError("Expression has no finite real values in the selected range.")

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=140)
    fig.patch.set_facecolor("#1e1f22")
    ax.set_facecolor("#2b2d31")
    ax.plot(xs, ys, color="#5865f2", linewidth=2.0, label=f"y = {expr}")
    ax.axhline(0, color="#949ba4", linewidth=0.8, alpha=0.6)
    ax.axvline(0, color="#949ba4", linewidth=0.8, alpha=0.6)
    ax.grid(True, color="#3f4147", linestyle="--", linewidth=0.6, alpha=0.8)
    ax.set_title(f"y = {expr}", color="#f2f3f5", fontsize=12, pad=10)
    ax.set_xlabel(sym.name, color="#dbdee1")
    ax.set_ylabel("y", color="#dbdee1")
    ax.tick_params(colors="#b5bac1")
    ax.legend(facecolor="#1e1f22", edgecolor="#3f4147", labelcolor="#f2f3f5")

    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", bbox_inches="tight")
    finally:
        plt.close(fig)

    return PlotResult(
        png_bytes=buf.getvalue(),
        expression=str(expr),
        variable=sym.name,
        x_min=x_min,
        x_max=x_max,
    )
