"""Orchestrator tool wrappers around the deterministic Python math engine."""

from __future__ import annotations

import asyncio
from typing import Any

from discord_lab.modules.math_assistant.engine import (
    algebra_operation,
    calculus_operation,
    evaluate_expression,
    matrix_operation,
    probability_stats,
    solve_system,
)
from discord_lab.modules.math_assistant.parser import MathInputError
from discord_lab.modules.math_assistant.units import convert_units
from discord_lab.orchestrator.tools import ToolContext, ToolDefinition, ToolRegistry, ToolResult


async def _run_math_call(tool_name: str, fn: Any, *args: Any, **kwargs: Any) -> ToolResult:
    try:
        result = await asyncio.to_thread(fn, *args, **kwargs)
    except MathInputError as exc:
        return ToolResult(tool_name=tool_name, success=False, error=str(exc))
    data = result.to_dict() if hasattr(result, "to_dict") else result
    return ToolResult(tool_name=tool_name, success=True, data=data)


async def _tool_math_evaluate(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    expr = str(args.get("expression", ""))
    return await _run_math_call("math_evaluate", evaluate_expression, expr)


async def _tool_math_algebra(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    return await _run_math_call(
        "math_algebra",
        algebra_operation,
        str(args.get("operation", "")),
        str(args.get("expression", "")),
        str(args.get("variable", "x") or "x"),
    )


async def _tool_math_solve_system(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    equations = [str(e) for e in args.get("equations", [])]
    variables = [str(v) for v in args.get("variables", [])]
    return await _run_math_call("math_solve_system", solve_system, equations, variables)


async def _tool_math_calculus(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    order_raw = args.get("order", 1)
    order = int(order_raw) if order_raw is not None else 1
    lower = str(args["lower"]) if args.get("lower") is not None else None
    upper = str(args["upper"]) if args.get("upper") is not None else None
    point = str(args["point"]) if args.get("point") is not None else None
    return await _run_math_call(
        "math_calculus",
        calculus_operation,
        str(args.get("operation", "")),
        str(args.get("expression", "")),
        str(args.get("variable", "x") or "x"),
        order=order,
        lower=lower,
        upper=upper,
        point=point,
    )


async def _tool_math_matrix(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    matrix_b = str(args["matrix_b"]) if args.get("matrix_b") is not None else None
    return await _run_math_call(
        "math_matrix",
        matrix_operation,
        str(args.get("operation", "")),
        str(args.get("matrix_a", "")),
        matrix_b,
    )


async def _tool_math_stats(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    values_raw = args.get("values")
    values = [float(v) for v in values_raw] if isinstance(values_raw, list) else None
    return await _run_math_call(
        "math_probability_stats",
        probability_stats,
        str(args.get("operation", "")),
        values=values,
        n=int(args["n"]) if args.get("n") is not None else None,
        k=int(args["k"]) if args.get("k") is not None else None,
        p=float(args["p"]) if args.get("p") is not None else None,
        mean=float(args.get("mean", 0.0) if args.get("mean") is not None else 0.0),
        std=float(args.get("std", 1.0) if args.get("std") is not None else 1.0),
        x=float(args["x"]) if args.get("x") is not None else None,
    )


async def _tool_math_convert_units(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    try:
        value = float(args["value"])
    except (KeyError, TypeError, ValueError):
        return ToolResult(
            tool_name="math_convert_units",
            success=False,
            error="Numeric 'value' is required for unit conversion.",
        )
    res = await _run_math_call(
        "math_convert_units",
        convert_units,
        value,
        str(args.get("from_unit", "")),
        str(args.get("to_unit", "")),
    )
    if res.success and hasattr(res.data, "output_value"):
        u = res.data
        return ToolResult(
            tool_name="math_convert_units",
            success=True,
            data={
                "input_value": u.input_value,
                "from_unit": u.from_unit,
                "to_unit": u.to_unit,
                "output_value": u.output_value,
                "category": u.category,
                "formula": u.formula,
            },
        )
    return res


def register_math_tools(registry: ToolRegistry) -> None:
    """Register all deterministic SymPy/NumPy math tools with ToolRegistry."""
    registry.register(
        ToolDefinition(
            name="math_evaluate",
            description="Deterministically evaluate arithmetic, scientific, or symbolic math expressions.",
            parameters={
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. '2**10 + sqrt(144)'"},
                },
                "required": ["expression"],
            },
            handler=_tool_math_evaluate,
            category="math",
        )
    )
    registry.register(
        ToolDefinition(
            name="math_algebra",
            description="Perform deterministic algebra: simplify, expand, factor, or solve an equation.",
            parameters={
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": ["simplify", "expand", "factor", "solve"]},
                    "expression": {"type": "string", "description": "Expression or equation like 'x**2 - 5*x + 6 = 0'"},
                    "variable": {"type": "string", "description": "Variable name (default 'x')"},
                },
                "required": ["operation", "expression"],
            },
            handler=_tool_math_algebra,
            category="math",
        )
    )
    registry.register(
        ToolDefinition(
            name="math_solve_system",
            description="Solve a system of equations deterministically with SymPy.",
            parameters={
                "type": "object",
                "properties": {
                    "equations": {"type": "array", "items": {"type": "string"}},
                    "variables": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["equations", "variables"],
            },
            handler=_tool_math_solve_system,
            category="math",
        )
    )
    registry.register(
        ToolDefinition(
            name="math_calculus",
            description="Compute exact derivatives, integrals, limits, or Taylor series with SymPy.",
            parameters={
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": ["diff", "integrate", "limit", "series"]},
                    "expression": {"type": "string"},
                    "variable": {"type": "string"},
                    "order": {"type": "integer"},
                    "lower": {"type": "string"},
                    "upper": {"type": "string"},
                    "point": {"type": "string"},
                },
                "required": ["operation", "expression"],
            },
            handler=_tool_math_calculus,
            category="math",
        )
    )
    registry.register(
        ToolDefinition(
            name="math_matrix",
            description="Perform exact matrix/linear algebra operations: det, inv, transpose, rank, trace, rref, eigenvals, add, mul, solve.",
            parameters={
                "type": "object",
                "properties": {
                    "operation": {
                        "type": "string",
                        "enum": ["det", "inv", "transpose", "rank", "trace", "rref", "eigenvals", "add", "mul", "solve"],
                    },
                    "matrix_a": {"type": "string", "description": "Matrix e.g. '[[1, 2], [3, 4]]' or '1, 2; 3, 4'"},
                    "matrix_b": {"type": "string", "description": "Optional second matrix or vector for add, mul, solve"},
                },
                "required": ["operation", "matrix_a"],
            },
            handler=_tool_math_matrix,
            category="math",
        )
    )
    registry.register(
        ToolDefinition(
            name="math_probability_stats",
            description="Compute descriptive stats (mean, median, std, variance, quartiles) or probabilities (ncr, npr, binomial, normal).",
            parameters={
                "type": "object",
                "properties": {
                    "operation": {"type": "string", "enum": ["describe", "ncr", "npr", "binomial", "normal"]},
                    "values": {"type": "array", "items": {"type": "number"}},
                    "n": {"type": "integer"},
                    "k": {"type": "integer"},
                    "p": {"type": "number"},
                    "mean": {"type": "number"},
                    "std": {"type": "number"},
                    "x": {"type": "number"},
                },
                "required": ["operation"],
            },
            handler=_tool_math_stats,
            category="math",
        )
    )
    registry.register(
        ToolDefinition(
            name="math_convert_units",
            description="Convert numeric values deterministically between compatible units (length, mass, temperature, time, speed, area, volume, data, angle, energy).",
            parameters={
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
            handler=_tool_math_convert_units,
            category="math",
        )
    )
