"""Application scope guard keeping Discord Lab focused on its supported domains."""

from __future__ import annotations

import re
from dataclasses import dataclass

SCOPE_REFUSAL_MESSAGE = (
    "I'm **Discord Lab**, so I only handle requests related to my core capabilities:\n"
    "• **Mathematics** (arithmetic, algebra, calculus, matrices, stats, unit conversions, graphing)\n"
    "• **Discord & Community Assistance** (commands, server rules, onboarding, summaries)\n"
    "• **Gaming** (recommendations, comparisons, builds, strategies)\n"
    "• **Stocks & Financial Research** (market analysis, ratios, comparisons, risk)\n"
    "• **Voice & Meeting Notes** (transcription & action items)\n\n"
    "Try `/math` for calculations or ask me something within these topics!"
)

# Signals indicating the query belongs to one of Discord Lab's core domains.
_IN_SCOPE_RE = re.compile(
    r"\b("
    r"math|calculate|compute|solve|equation|algebra|calculus|derivative|differentiate|"
    r"integral|integrate|limit|taylor|series|matrix|matrices|determinant|eigenvalue|"
    r"inverse|rref|vector|probability|statistics|mean|median|std|variance|binomial|"
    r"normal\s+distribution|convert|unit|celsius|fahrenheit|kelvin|kilometer|miles|"
    r"plot|graph|polynomial|logarithm|factorial|trigonometry|sin|cos|tan|sqrt|"
    r"discord|server|channel|role|mod|moderation|onboarding|rule|rules|summary|summarize|"
    r"meeting|voice|transcript|action\s+item|"
    r"game|gaming|fps|rpg|mmo|steam|playstation|xbox|nintendo|gpu|loadout|build|"
    r"strategy|boss|level|pc\s+spec|"
    r"stock|stocks|share|shares|equity|ticker|etf|dividend|p/e|valuation|balance\s+sheet|"
    r"earnings|revenue|market\s+cap|bullish|bearish|portfolio|finance|financial|"
    r"utc|time|date|help|ping|discord\s+lab|capable|capabilities|commands?"
    r")\b",
    re.IGNORECASE,
)

# Explicit off-topic categories that are outside Discord Lab's scope.
_OFF_TOPIC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(recipe|cook|cooking|bake|baking|ingredient|biryani|pasta|cake|soup|dinner\s+idea)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(horoscope|zodiac|astrology|tarot|palm\s+reading|birth\s+chart)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(diagnose|diagnosis|symptom|prescription|dosage|medicine|headache|rash|chest\s+pain|doctor)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(dating\s+advice|breakup|girlfriend|boyfriend|crush|flirt|love\s+letter|love\s+poem|romantic)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(legal\s+advice|lawsuit|sue\s+someone|attorney|divorce\s+lawyer|contract\s+dispute)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(makeup|skincare|hairstyle|outfit\s+idea|fashion\s+tip)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(write\s+(me\s+)?a\s+(poem|story|novel|song|lyrics|fanfic|essay\s+about\s+love)|roleplay)\b",
        re.IGNORECASE,
    ),
)

_MATH_EXPRESSION_HINT_RE = re.compile(r"(\d+\s*[\+\-\*/\^=]\s*\d+)|(\b[xyz]\s*[\+\-\*/\^=])")


@dataclass(frozen=True, slots=True)
class ScopeDecision:
    """Result of checking whether a user prompt is within Discord Lab's scope."""

    allowed: bool
    reason: str | None = None


def check_prompt_scope(prompt: str) -> ScopeDecision:
    """Deterministically reject clearly off-topic queries while keeping valid ones."""
    text = prompt.strip()
    if not text:
        return ScopeDecision(allowed=False, reason="Empty prompt.")

    if _IN_SCOPE_RE.search(text) or _MATH_EXPRESSION_HINT_RE.search(text):
        return ScopeDecision(allowed=True)

    for pattern in _OFF_TOPIC_PATTERNS:
        if pattern.search(text):
            return ScopeDecision(
                allowed=False,
                reason=f"Matched off-topic filter: {pattern.pattern}",
            )

    return ScopeDecision(allowed=True)
