"""Unit tests for Discord Lab Phase 3 (scope guard and deterministic math engine)."""

from __future__ import annotations

import importlib.util
import unittest

from discord_lab.llm.base import LLMProvider, LLMResponse
from discord_lab.orchestrator import AIOrchestrator, ToolContext, ToolRegistry, check_prompt_scope

HAS_MATH_STACK = all(
    importlib.util.find_spec(pkg) is not None for pkg in ("sympy", "numpy", "matplotlib")
)


class _SpyLLMProvider(LLMProvider):
    provider_name = "spy"

    def __init__(self) -> None:
        self.called = False

    async def generate(self, messages, *, tools=None, max_tokens=None, temperature=None):
        self.called = True
        return LLMResponse(content="ok", model="spy")


class TestScopeGuard(unittest.IsolatedAsyncioTestCase):
    """Tests that off-topic queries are rejected and valid domain queries pass."""

    def test_blocks_off_topic_and_allows_domain_queries(self) -> None:
        self.assertFalse(check_prompt_scope("Give me a chicken biryani recipe").allowed)
        self.assertFalse(check_prompt_scope("What does my horoscope say today?").allowed)
        self.assertFalse(check_prompt_scope("Write me a love poem for my crush").allowed)
        self.assertFalse(check_prompt_scope("Diagnose my chest pain symptoms").allowed)

        self.assertTrue(check_prompt_scope("Solve x**2 - 5*x + 6 = 0").allowed)
        self.assertTrue(check_prompt_scope("2 + 2").allowed)
        self.assertTrue(check_prompt_scope("Recommend an RPG game under $20").allowed)
        self.assertTrue(check_prompt_scope("Compare AAPL and MSFT stock P/E ratios").allowed)
        self.assertTrue(check_prompt_scope("Summarize today's Discord server rules").allowed)

    async def test_orchestrator_blocks_off_topic_without_calling_llm(self) -> None:
        spy = _SpyLLMProvider()
        orch = AIOrchestrator(llm_provider=spy, tool_registry=ToolRegistry())
        ctx = ToolContext(guild_id=1, channel_id=2, user_id=3, username="User#1")

        result = await orch.run("Give me a chocolate cake recipe", context=ctx)
        self.assertTrue(result.blocked_by_scope)
        self.assertFalse(spy.called)
        self.assertIn("Discord Lab", result.content)


@unittest.skipUnless(HAS_MATH_STACK, "sympy/numpy/matplotlib not installed yet")
class TestMathEngine(unittest.IsolatedAsyncioTestCase):
    """Tests for deterministic SymPy, NumPy, unit conversion, and Matplotlib engine."""

    def test_safe_parser_blocks_dangerous_inputs(self) -> None:
        from discord_lab.modules.math_assistant.parser import MathInputError, safe_parse_expr

        for bad in (
            "__import__('os').system('dir')",
            "open('secret.txt')",
            "lambda x: x",
            "10**10**10",
            "factorial(9999)",
        ):
            with self.assertRaises(MathInputError):
                safe_parse_expr(bad)

    def test_arithmetic_algebra_and_system(self) -> None:
        from discord_lab.modules.math_assistant import (
            algebra_operation,
            evaluate_expression,
            solve_system,
        )

        ev = evaluate_expression("2**10 + sqrt(144)")
        self.assertEqual(ev.exact_result, "1036")

        trig = evaluate_expression("sin(pi/6)")
        self.assertEqual(trig.exact_result, "1/2")

        factored = algebra_operation("factor", "x**2 - 9")
        self.assertEqual(factored.exact_result, "(x - 3)*(x + 3)")

        solved = algebra_operation("solve", "x**2 - 5*x + 6 = 0")
        self.assertIn("2", solved.exact_result)
        self.assertIn("3", solved.exact_result)

        sys_res = solve_system(["x + y = 10", "x - y = 2"], ["x", "y"])
        self.assertIn("6", sys_res.exact_result)
        self.assertIn("4", sys_res.exact_result)

    def test_calculus_operations(self) -> None:
        from discord_lab.modules.math_assistant import calculus_operation

        d = calculus_operation("diff", "x**3", "x")
        self.assertEqual(d.exact_result, "3*x**2")

        definite = calculus_operation("integrate", "x**2", "x", lower="0", upper="3")
        self.assertEqual(definite.exact_result, "9")

        lim = calculus_operation("limit", "sin(x)/x", "x", point="0")
        self.assertEqual(lim.exact_result, "1")

    def test_matrix_and_probability_stats(self) -> None:
        from discord_lab.modules.math_assistant import (
            MathInputError,
            matrix_operation,
            probability_stats,
        )

        det = matrix_operation("det", "[[1, 2], [3, 4]]")
        self.assertEqual(det.exact_result, "-2")

        sol = matrix_operation("solve", "2, 1; 1, 3", "5; 5")
        self.assertEqual(sol.exact_result, "[[2], [1]]")

        with self.assertRaises(MathInputError):
            matrix_operation("inv", "[[1, 2], [2, 4]]")

        stats = probability_stats("describe", values=[10, 20, 30, 40])
        self.assertAlmostEqual(stats["mean"], 25.0)
        self.assertEqual(stats["count"], 4)

        comb = probability_stats("ncr", n=5, k=2)
        self.assertEqual(comb["result"], 10)

        norm = probability_stats("normal", x=0.0, mean=0.0, std=1.0)
        self.assertAlmostEqual(norm["cdf"], 0.5)

    def test_unit_conversions_and_plotting(self) -> None:
        from discord_lab.modules.math_assistant import (
            MathInputError,
            convert_units,
            plot_function_png,
        )

        temp = convert_units(100.0, "c", "f")
        self.assertAlmostEqual(temp.output_value, 212.0)

        dist = convert_units(5.0, "km", "m")
        self.assertAlmostEqual(dist.output_value, 5000.0)

        with self.assertRaises(MathInputError):
            convert_units(10.0, "kg", "km")

        plot = plot_function_png("1/x", x_min=-5.0, x_max=5.0)
        self.assertTrue(plot.png_bytes.startswith(b"\x89PNG\r\n\x1a\n"))

    async def test_math_tools_registered_and_executable(self) -> None:
        from discord_lab.modules.math_assistant.tools import register_math_tools

        registry = ToolRegistry()
        register_math_tools(registry)
        ctx = ToolContext(guild_id=1, channel_id=2, user_id=3, username="Tester")

        res = await registry.execute(
            "math_algebra",
            {"operation": "solve", "expression": "2*x - 8 = 0", "variable": "x"},
            ctx,
        )
        self.assertTrue(res.success)
        self.assertEqual(res.data["exact_result"], "x = 4")


if __name__ == "__main__":
    unittest.main()
