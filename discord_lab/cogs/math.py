"""Dedicated deterministic /math slash-command group (zero LLM calculations)."""

from __future__ import annotations

import asyncio
import io
from typing import TYPE_CHECKING, Literal

import discord
from discord import app_commands
from discord.ext import commands

from discord_lab.modules.math_assistant import (
    MathInputError,
    MathResult,
    algebra_operation,
    calculus_operation,
    convert_units,
    evaluate_expression,
    matrix_operation,
    plot_function_png,
    probability_stats,
    solve_system,
)

if TYPE_CHECKING:
    from discord_lab.bot import DiscordLabBot


def _format_math_embed(title: str, result: MathResult) -> discord.Embed:
    embed = discord.Embed(title=title, color=discord.Color.green())
    embed.add_field(name="Input", value=f"`{result.input_expr}`", inline=False)
    embed.add_field(name="Exact Result", value=f"```{result.exact_result}```", inline=False)
    if result.approx_result and result.approx_result != result.exact_result:
        embed.add_field(name="Decimal Approximation", value=f"`{result.approx_result}`", inline=False)
    if result.steps:
        steps_text = "\n".join(f"{i}. {s}" for i, s in enumerate(result.steps, start=1))
        embed.add_field(name="Steps", value=steps_text[:1024], inline=False)
    embed.set_footer(text="Computed deterministically via SymPy/NumPy (no LLM estimation)")
    return embed


class MathCog(commands.GroupCog, name="math", description="Deterministic basic and advanced mathematics."):
    """Handles /math subcommands executed strictly by SymPy, NumPy, and Matplotlib."""

    def __init__(self, bot: DiscordLabBot) -> None:
        self.bot = bot
        super().__init__()

    @app_commands.command(name="eval", description="Evaluate arithmetic, scientific, or symbolic expressions.")
    @app_commands.describe(expression="e.g. (2**10 + sqrt(144)) / 3", private="Hide response from others")
    async def math_eval(
        self,
        interaction: discord.Interaction,
        expression: str,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        try:
            res = await asyncio.to_thread(evaluate_expression, expression)
        except MathInputError as exc:
            await interaction.followup.send(f"Math input error: {exc}", ephemeral=True)
            return
        await interaction.followup.send(embed=_format_math_embed("Math Evaluation", res), ephemeral=private)

    @app_commands.command(name="algebra", description="Simplify, expand, factor, or solve algebraic equations.")
    @app_commands.describe(
        operation="Algebra operation",
        expression="Expression or equation (e.g. x**2 - 5*x + 6 = 0)",
        variable="Variable name (default: x)",
        private="Hide response from others",
    )
    async def math_algebra(
        self,
        interaction: discord.Interaction,
        operation: Literal["simplify", "expand", "factor", "solve"],
        expression: str,
        variable: str = "x",
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        try:
            res = await asyncio.to_thread(algebra_operation, operation, expression, variable)
        except MathInputError as exc:
            await interaction.followup.send(f"Math input error: {exc}", ephemeral=True)
            return
        await interaction.followup.send(
            embed=_format_math_embed(f"Algebra ({operation})", res),
            ephemeral=private,
        )

    @app_commands.command(name="system", description="Solve a system of simultaneous equations.")
    @app_commands.describe(
        equations="Semicolon-separated equations, e.g. x + y = 10; x - y = 2",
        variables="Comma-separated variables, e.g. x, y",
        private="Hide response from others",
    )
    async def math_system(
        self,
        interaction: discord.Interaction,
        equations: str,
        variables: str,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        eq_list = [e.strip() for e in equations.split(";") if e.strip()]
        var_list = [v.strip() for v in variables.split(",") if v.strip()]
        try:
            res = await asyncio.to_thread(solve_system, eq_list, var_list)
        except MathInputError as exc:
            await interaction.followup.send(f"Math input error: {exc}", ephemeral=True)
            return
        await interaction.followup.send(embed=_format_math_embed("System Solver", res), ephemeral=private)

    @app_commands.command(name="calculus", description="Differentiate, integrate, or compute limits & Taylor series.")
    @app_commands.describe(
        operation="Calculus operation",
        expression="Expression, e.g. x**3 * sin(x)",
        variable="Variable (default: x)",
        order="Derivative or Taylor series order (default: 1)",
        lower="Optional lower bound for definite integral",
        upper="Optional upper bound for definite integral",
        point="Limit or series expansion point (e.g. 0 or oo)",
        private="Hide response from others",
    )
    async def math_calculus(
        self,
        interaction: discord.Interaction,
        operation: Literal["diff", "integrate", "limit", "series"],
        expression: str,
        variable: str = "x",
        order: int = 1,
        lower: str | None = None,
        upper: str | None = None,
        point: str | None = None,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        try:
            res = await asyncio.to_thread(
                calculus_operation,
                operation,
                expression,
                variable,
                order=order,
                lower=lower,
                upper=upper,
                point=point,
            )
        except MathInputError as exc:
            await interaction.followup.send(f"Math input error: {exc}", ephemeral=True)
            return
        await interaction.followup.send(
            embed=_format_math_embed(f"Calculus ({operation})", res),
            ephemeral=private,
        )

    @app_commands.command(name="matrix", description="Run exact linear algebra and matrix operations.")
    @app_commands.describe(
        operation="Matrix operation",
        matrix_a="Matrix A e.g. [[1, 2], [3, 4]] or 1, 2; 3, 4",
        matrix_b="Optional Matrix B or RHS vector for add, mul, or solve",
        private="Hide response from others",
    )
    async def math_matrix(
        self,
        interaction: discord.Interaction,
        operation: Literal["det", "inv", "transpose", "rank", "trace", "rref", "eigenvals", "add", "mul", "solve"],
        matrix_a: str,
        matrix_b: str | None = None,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        try:
            res = await asyncio.to_thread(matrix_operation, operation, matrix_a, matrix_b)
        except MathInputError as exc:
            await interaction.followup.send(f"Math input error: {exc}", ephemeral=True)
            return
        await interaction.followup.send(
            embed=_format_math_embed(f"Linear Algebra ({operation})", res),
            ephemeral=private,
        )

    @app_commands.command(name="stats", description="Compute statistics or exact combinatorics/probability.")
    @app_commands.describe(
        operation="Statistics or probability operation",
        values="Comma-separated numbers for describe (e.g. 10, 20, 30, 40)",
        n="Total trials/items (for ncr, npr, binomial)",
        k="Selected items/successes (for ncr, npr, binomial)",
        p="Success probability 0..1 (for binomial)",
        mean="Normal mean (default 0)",
        std="Normal standard deviation > 0 (default 1)",
        x="Value for normal PDF/CDF",
        private="Hide response from others",
    )
    async def math_stats(
        self,
        interaction: discord.Interaction,
        operation: Literal["describe", "ncr", "npr", "binomial", "normal"],
        values: str | None = None,
        n: int | None = None,
        k: int | None = None,
        p: float | None = None,
        mean: float = 0.0,
        std: float = 1.0,
        x: float | None = None,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        parsed_values: list[float] | None = None
        if values is not None:
            try:
                parsed_values = [float(item.strip()) for item in values.split(",") if item.strip()]
            except ValueError:
                await interaction.followup.send(
                    "Math input error: `values` must be comma-separated numbers.",
                    ephemeral=True,
                )
                return

        try:
            stats = await asyncio.to_thread(
                probability_stats,
                operation,
                values=parsed_values,
                n=n,
                k=k,
                p=p,
                mean=mean,
                std=std,
                x=x,
            )
        except MathInputError as exc:
            await interaction.followup.send(f"Math input error: {exc}", ephemeral=True)
            return

        embed = discord.Embed(title=f"Probability & Statistics ({operation})", color=discord.Color.green())
        for key, val in stats.items():
            if key == "operation":
                continue
            formatted = f"{val:.6g}" if isinstance(val, float) else str(val)
            embed.add_field(name=key, value=f"`{formatted}`", inline=True)
        embed.set_footer(text="Computed deterministically via NumPy/math")
        await interaction.followup.send(embed=embed, ephemeral=private)

    @app_commands.command(name="convert", description="Convert units deterministically (length, mass, temp, speed, data, etc.).")
    @app_commands.describe(
        value="Numeric value to convert",
        from_unit="Source unit (e.g. km, lb, c, mph, gb)",
        to_unit="Target unit (e.g. mi, kg, f, m/s, mib)",
        private="Hide response from others",
    )
    async def math_convert(
        self,
        interaction: discord.Interaction,
        value: float,
        from_unit: str,
        to_unit: str,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        try:
            res = await asyncio.to_thread(convert_units, value, from_unit, to_unit)
        except MathInputError as exc:
            await interaction.followup.send(f"Unit conversion error: {exc}", ephemeral=True)
            return

        embed = discord.Embed(title=f"Unit Conversion ({res.category})", color=discord.Color.green())
        embed.add_field(
            name="Result",
            value=f"`{res.input_value:g} {res.from_unit}` = **`{res.output_value:.8g} {res.to_unit}`**",
            inline=False,
        )
        embed.add_field(name="Formula", value=f"`{res.formula}`", inline=False)
        embed.set_footer(text="Computed deterministically (no LLM estimation)")
        await interaction.followup.send(embed=embed, ephemeral=private)

    @app_commands.command(name="plot", description="Plot a 2D mathematical function y = f(x) as a PNG graph.")
    @app_commands.describe(
        expression="Function of one variable, e.g. sin(x) * exp(-0.1*x**2)",
        variable="Independent variable (default: x)",
        x_min="Minimum x value (default: -10)",
        x_max="Maximum x value (default: 10)",
        private="Hide response from others",
    )
    async def math_plot(
        self,
        interaction: discord.Interaction,
        expression: str,
        variable: str = "x",
        x_min: float = -10.0,
        x_max: float = 10.0,
        private: bool = False,
    ) -> None:
        await interaction.response.defer(thinking=True, ephemeral=private)
        try:
            plot = await asyncio.to_thread(
                plot_function_png,
                expression,
                variable,
                x_min=x_min,
                x_max=x_max,
            )
        except MathInputError as exc:
            await interaction.followup.send(f"Plot error: {exc}", ephemeral=True)
            return

        file = discord.File(io.BytesIO(plot.png_bytes), filename="discord_lab_plot.png")
        await interaction.followup.send(
            content=f"Plot of `y = {plot.expression}` on `[{plot.x_min:g}, {plot.x_max:g}]`",
            file=file,
            ephemeral=private,
        )


async def setup(bot: DiscordLabBot) -> None:
    """Register the MathCog with the Discord Lab bot."""
    await bot.add_cog(MathCog(bot))
