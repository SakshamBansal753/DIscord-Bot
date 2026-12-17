"""SymPy & NumPy mathematical assistant module (Phase 3)."""

from discord_lab.modules.math_assistant.engine import (
    MathResult,
    PlotResult,
    algebra_operation,
    calculus_operation,
    evaluate_expression,
    matrix_operation,
    plot_function_png,
    probability_stats,
    solve_system,
)
from discord_lab.modules.math_assistant.parser import MathInputError
from discord_lab.modules.math_assistant.units import UnitConversionResult, convert_units

__all__ = [
    "MathInputError",
    "MathResult",
    "PlotResult",
    "UnitConversionResult",
    "algebra_operation",
    "calculus_operation",
    "convert_units",
    "evaluate_expression",
    "matrix_operation",
    "plot_function_png",
    "probability_stats",
    "solve_system",
]
