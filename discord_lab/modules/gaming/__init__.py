"""Gaming recommendations, comparisons, builds, and live catalog module (Phase 5)."""

from discord_lab.modules.gaming.client import GameSummary, GamingAPIClient
from discord_lab.modules.gaming.tools import register_gaming_tools

__all__ = [
    "GameSummary",
    "GamingAPIClient",
    "register_gaming_tools",
]
