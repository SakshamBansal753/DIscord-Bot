"""Async gaming data client backed by Steam Store, FreeToGame, and CheapShark."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger(__name__)

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(text: str, max_len: int = 320) -> str:
    cleaned = _HTML_TAG_RE.sub(" ", text or "")
    cleaned = " ".join(cleaned.split())
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3] + "..."


@dataclass(frozen=True, slots=True)
class GameSummary:
    """Normalized game metadata retrieved from live gaming sources."""

    title: str
    source: str
    platforms: tuple[str, ...]
    genres: tuple[str, ...]
    price_display: str
    discount_percent: int = 0
    release_date: str | None = None
    summary: str = ""
    pc_min_requirements: str = ""
    metacritic_score: int | None = None
    url: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-friendly dict for LLM tool responses."""
        return {
            "title": self.title,
            "source": self.source,
            "platforms": list(self.platforms),
            "genres": list(self.genres),
            "price": self.price_display,
            "discount_percent": self.discount_percent,
            "release_date": self.release_date,
            "summary": self.summary,
            "pc_min_requirements": self.pc_min_requirements,
            "metacritic_score": self.metacritic_score,
            "url": self.url,
        }


class GamingAPIClient:
    """Retrieves current game catalog, pricing, specs, and deals via public APIs."""

    STEAM_SEARCH_URL = "https://store.steampowered.com/api/storesearch/"
    STEAM_DETAILS_URL = "https://store.steampowered.com/api/appdetails"
    FREETOGAME_LIST_URL = "https://www.freetogame.com/api/games"
    CHEAPSHARK_DEALS_URL = "https://www.cheapshark.com/api/1.0/deals"

    def __init__(
        self,
        *,
        timeout_seconds: float = 12.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(timeout_seconds),
            headers={"User-Agent": "DiscordLabBot/0.4 (+https://github.com)"},
        )

    async def close(self) -> None:
        """Close the underlying HTTP client when owned by this instance."""
        if self._owns_client:
            await self._client.aclose()

    async def search_steam_games(
        self,
        query: str,
        *,
        limit: int = 5,
        include_details: bool = True,
    ) -> list[GameSummary]:
        """Search Steam Store games and optionally enrich with full app details."""
        cleaned = query.strip()
        if not cleaned:
            return []
        capped_limit = max(1, min(limit, 8))

        data = await self._get_json(
            self.STEAM_SEARCH_URL,
            params={"term": cleaned, "l": "english", "cc": "US"},
        )
        items = data.get("items") if isinstance(data, dict) else None
        if not isinstance(items, list):
            return []

        results: list[GameSummary] = []
        for item in items[:capped_limit]:
            if not isinstance(item, dict):
                continue
            app_id = item.get("id")
            if include_details and isinstance(app_id, int):
                detailed = await self.get_steam_app_details(app_id)
                if detailed is not None:
                    results.append(detailed)
                    continue
            results.append(_steam_search_item_to_summary(item))
        return results

    async def get_steam_app_details(self, app_id: int) -> GameSummary | None:
        """Fetch full Steam store metadata, pricing, and PC requirements for app_id."""
        data = await self._get_json(
            self.STEAM_DETAILS_URL,
            params={"appids": str(app_id), "cc": "us", "l": "english"},
        )
        if not isinstance(data, dict):
            return None
        entry = data.get(str(app_id))
        if not isinstance(entry, dict) or not entry.get("success"):
            return None
        info = entry.get("data")
        if not isinstance(info, dict):
            return None

        platforms_dict = info.get("platforms") or {}
        platforms = tuple(
            name.title()
            for name in ("windows", "mac", "linux")
            if isinstance(platforms_dict, dict) and platforms_dict.get(name)
        )
        genres = tuple(
            str(g["description"])
            for g in (info.get("genres") or [])
            if isinstance(g, dict) and g.get("description")
        )

        is_free = bool(info.get("is_free"))
        price_obj = info.get("price_overview")
        discount = 0
        if is_free:
            price_display = "Free to Play"
        elif isinstance(price_obj, dict) and price_obj.get("final_formatted"):
            price_display = str(price_obj["final_formatted"])
            discount = int(price_obj.get("discount_percent") or 0)
        else:
            price_display = "Price unavailable"

        pc_reqs = info.get("pc_requirements")
        min_req = ""
        if isinstance(pc_reqs, dict) and pc_reqs.get("minimum"):
            min_req = _strip_html(str(pc_reqs["minimum"]), max_len=280)

        metacritic_obj = info.get("metacritic")
        metacritic_score = (
            int(metacritic_obj["score"])
            if isinstance(metacritic_obj, dict) and isinstance(metacritic_obj.get("score"), int)
            else None
        )

        release_obj = info.get("release_date")
        release_date = (
            str(release_obj.get("date"))
            if isinstance(release_obj, dict) and release_obj.get("date")
            else None
        )

        return GameSummary(
            title=str(info.get("name") or f"Steam App {app_id}"),
            source="Steam Store",
            platforms=platforms or ("PC",),
            genres=genres,
            price_display=price_display,
            discount_percent=discount,
            release_date=release_date,
            summary=_strip_html(str(info.get("short_description") or "")),
            pc_min_requirements=min_req,
            metacritic_score=metacritic_score,
            url=f"https://store.steampowered.com/app/{app_id}/",
        )

    async def search_freetogame(
        self,
        *,
        genre: str | None = None,
        platform: str | None = None,
        limit: int = 6,
    ) -> list[GameSummary]:
        """Fetch live free-to-play games from FreeToGame filtered by genre/platform."""
        params: dict[str, str] = {"sort-by": "popularity"}
        if genre and genre.strip():
            params["category"] = genre.strip().lower().replace(" ", "-")
        if platform and platform.strip().lower() in {"pc", "browser", "all"}:
            params["platform"] = platform.strip().lower()

        data = await self._get_json(self.FREETOGAME_LIST_URL, params=params)
        if not isinstance(data, list):
            return []

        capped_limit = max(1, min(limit, 10))
        results: list[GameSummary] = []
        for item in data[:capped_limit]:
            if not isinstance(item, dict):
                continue
            results.append(
                GameSummary(
                    title=str(item.get("title") or "Unknown"),
                    source="FreeToGame",
                    platforms=(str(item.get("platform") or "PC"),),
                    genres=(str(item.get("genre") or "General"),),
                    price_display="Free to Play",
                    release_date=str(item.get("release_date") or "") or None,
                    summary=_strip_html(str(item.get("short_description") or "")),
                    url=str(item.get("game_url") or ""),
                )
            )
        return results

    async def search_budget_deals(
        self,
        *,
        max_price_usd: float = 15.0,
        title: str | None = None,
        limit: int = 6,
    ) -> list[GameSummary]:
        """Fetch current discounted PC deals under max_price_usd from CheapShark."""
        capped_limit = max(1, min(limit, 10))
        params: dict[str, Any] = {
            "upperPrice": f"{max(0.0, max_price_usd):.2f}",
            "onSale": "1",
            "pageSize": str(capped_limit),
            "sortBy": "Deal Rating",
        }
        if title and title.strip():
            params["title"] = title.strip()

        data = await self._get_json(self.CHEAPSHARK_DEALS_URL, params=params)
        if not isinstance(data, list):
            return []

        results: list[GameSummary] = []
        for item in data[:capped_limit]:
            if not isinstance(item, dict):
                continue
            sale_price = item.get("salePrice")
            normal_price = item.get("normalPrice")
            savings = float(item.get("savings") or 0.0)
            price_text = (
                f"${sale_price} (was ${normal_price})"
                if sale_price and normal_price
                else f"${sale_price or 'N/A'}"
            )
            meta_raw = item.get("metacriticScore")
            meta_score = int(meta_raw) if str(meta_raw or "").isdigit() and int(meta_raw) > 0 else None
            deal_id = item.get("dealID")
            deal_url = f"https://www.cheapshark.com/redirect?dealID={deal_id}" if deal_id else ""

            results.append(
                GameSummary(
                    title=str(item.get("title") or "Unknown Deal"),
                    source="CheapShark Deals",
                    platforms=("PC",),
                    genres=(),
                    price_display=price_text,
                    discount_percent=round(savings),
                    metacritic_score=meta_score,
                    url=deal_url,
                )
            )
        return results

    async def lookup_game(self, title: str) -> GameSummary | None:
        """Look up the best live match for a single game title."""
        matches = await self.search_steam_games(title, limit=1, include_details=True)
        return matches[0] if matches else None

    async def _get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
    ) -> Any:
        try:
            response = await self._client.get(url, params=params)
            if response.status_code >= 400:
                logger.warning("Gaming API HTTP %s for %s", response.status_code, url)
                return None
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            logger.warning("Gaming API request failed for %s: %s", url, type(exc).__name__)
            return None


def _steam_search_item_to_summary(item: dict[str, Any]) -> GameSummary:
    app_id = item.get("id")
    platforms_dict = item.get("platforms") or {}
    platforms = tuple(
        name.title()
        for name in ("windows", "mac", "linux")
        if isinstance(platforms_dict, dict) and platforms_dict.get(name)
    )
    price_info = item.get("price")
    if isinstance(price_info, dict) and isinstance(price_info.get("final"), int):
        final_cents = price_info["final"]
        price_display = "Free to Play" if final_cents == 0 else f"${final_cents / 100:.2f}"
        discount = int(price_info.get("discount_percent") or 0)
    else:
        price_display = "Price unavailable"
        discount = 0

    meta_raw = item.get("metascore")
    meta_score = int(meta_raw) if str(meta_raw or "").isdigit() else None

    return GameSummary(
        title=str(item.get("name") or "Unknown"),
        source="Steam Store",
        platforms=platforms or ("PC",),
        genres=(),
        price_display=price_display,
        discount_percent=discount,
        metacritic_score=meta_score,
        url=f"https://store.steampowered.com/app/{app_id}/" if app_id else "",
    )
