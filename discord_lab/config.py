"""Environment-based configuration loading and validation for Discord Lab."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


_PLACEHOLDER_VALUES = {
    "your_discord_bot_token_here",
    "your_llm_api_key_here",
    "changeme",
    "replace_me",
}
_MAX_FALLBACK_PROVIDERS = 5


def _load_dotenv_file(dotenv_path: Path | None = None) -> None:
    """Load environment variables from .env without overriding real env vars."""
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=dotenv_path, override=False)
        return
    except ImportError:
        pass

    target = dotenv_path or (Path.cwd() / ".env")
    if not target.is_file():
        return
    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _parse_bool(raw: str | None, default: bool = False) -> bool:
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int(name: str, raw: str | None, default: int, minimum: int = 1) -> int:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}.") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got {value}.")
    return value


def _parse_float(
    name: str,
    raw: str | None,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}.") from exc
    if not (minimum <= value <= maximum):
        raise ConfigError(
            f"{name} must be between {minimum} and {maximum}, got {value}."
        )
    return value


def _is_local_url(url: str) -> bool:
    parsed = urlparse(url)
    return (parsed.hostname or "").lower() in {"localhost", "127.0.0.1", "::1"}


def _validate_url(name: str, url: str) -> str:
    cleaned = url.strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ConfigError(f"{name} must be a valid http(s) URL, got {url!r}.")
    return cleaned


def _resolve_api_key(name: str, raw_key: str, base_url: str, *, allow_ollama: bool = True) -> str:
    cleaned = raw_key.strip()
    if cleaned and cleaned not in _PLACEHOLDER_VALUES:
        return cleaned
    if allow_ollama and _is_local_url(base_url):
        return "local-no-key"
    raise ConfigError(
        f"{name} is missing or still set to a placeholder. "
        f"Add a valid API key for {name} in .env (or use a local Ollama URL)."
    )


@dataclass(frozen=True, slots=True)
class LLMProviderConfig:
    """Configuration for a single OpenAI-compatible LLM provider."""

    name: str
    base_url: str
    api_key: str
    model: str


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated runtime configuration for Discord Lab."""

    discord_token: str
    discord_guild_id: int | None
    enable_message_content_intent: bool
    llm_base_url: str
    llm_api_key: str
    llm_model: str
    llm_timeout_seconds: float
    llm_max_tokens: int
    llm_temperature: float
    log_level: str
    llm_fallbacks: tuple[LLMProviderConfig, ...] = ()
    google_cse_api_key: str = ""
    google_cse_cx: str = ""

    def llm_providers(self) -> tuple[LLMProviderConfig, ...]:
        """Return primary provider followed by any configured fallback providers."""
        primary = LLMProviderConfig(
            name="primary",
            base_url=self.llm_base_url,
            api_key=self.llm_api_key,
            model=self.llm_model,
        )
        return (primary, *self.llm_fallbacks)

    def secret_values(self) -> tuple[str, ...]:
        """Return sensitive strings that must never appear in logs."""
        fallback_keys = tuple(fb.api_key for fb in self.llm_fallbacks)
        extras = (self.google_cse_api_key,) if self.google_cse_api_key else ()
        return (self.discord_token, self.llm_api_key, *fallback_keys, *extras)


def _load_fallback_providers() -> tuple[LLMProviderConfig, ...]:
    fallbacks: list[LLMProviderConfig] = []
    for idx in range(1, _MAX_FALLBACK_PROVIDERS + 1):
        prefix = f"LLM_FALLBACK_{idx}"
        raw_url = os.getenv(f"{prefix}_BASE_URL", "").strip()
        raw_key = os.getenv(f"{prefix}_API_KEY", "").strip()
        raw_model = os.getenv(f"{prefix}_MODEL", "").strip()
        raw_name = os.getenv(f"{prefix}_NAME", "").strip() or f"fallback_{idx}"

        if not raw_url and not raw_key and not raw_model:
            continue
        if not raw_url or not raw_model:
            raise ConfigError(
                f"{prefix} is partially configured: both {prefix}_BASE_URL and "
                f"{prefix}_MODEL are required."
            )

        base_url = _validate_url(f"{prefix}_BASE_URL", raw_url)
        api_key = _resolve_api_key(f"{prefix}_API_KEY", raw_key, base_url)
        fallbacks.append(
            LLMProviderConfig(
                name=raw_name,
                base_url=base_url,
                api_key=api_key,
                model=raw_model,
            )
        )
    return tuple(fallbacks)


def load_settings(dotenv_path: Path | None = None) -> Settings:
    """Load and validate Settings from environment variables and optional .env file."""
    _load_dotenv_file(dotenv_path)

    discord_token = os.getenv("DISCORD_TOKEN", "").strip()
    if not discord_token or discord_token in _PLACEHOLDER_VALUES:
        raise ConfigError(
            "DISCORD_TOKEN is missing or still set to a placeholder. "
            "Copy .env.example to .env and paste your Discord Bot Token from the "
            "Discord Developer Portal."
        )

    guild_raw = os.getenv("DISCORD_GUILD_ID", "").strip()
    discord_guild_id: int | None = None
    if guild_raw:
        try:
            discord_guild_id = int(guild_raw)
        except ValueError as exc:
            raise ConfigError(
                f"DISCORD_GUILD_ID must be a numeric server ID, got {guild_raw!r}."
            ) from exc

    llm_base_url = _validate_url(
        "LLM_BASE_URL",
        os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
    )
    llm_api_key = _resolve_api_key(
        "LLM_API_KEY",
        os.getenv("LLM_API_KEY", ""),
        llm_base_url,
    )

    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini").strip()
    if not llm_model:
        raise ConfigError("LLM_MODEL cannot be empty.")

    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"
    if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
        raise ConfigError(
            f"LOG_LEVEL must be DEBUG, INFO, WARNING, ERROR, or CRITICAL; got {log_level!r}."
        )

    return Settings(
        discord_token=discord_token,
        discord_guild_id=discord_guild_id,
        enable_message_content_intent=_parse_bool(
            os.getenv("ENABLE_MESSAGE_CONTENT_INTENT"), default=False
        ),
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        llm_timeout_seconds=_parse_float(
            "LLM_TIMEOUT_SECONDS",
            os.getenv("LLM_TIMEOUT_SECONDS"),
            default=45.0,
            minimum=1.0,
            maximum=300.0,
        ),
        llm_max_tokens=_parse_int(
            "LLM_MAX_TOKENS",
            os.getenv("LLM_MAX_TOKENS"),
            default=1200,
            minimum=64,
        ),
        llm_temperature=_parse_float(
            "LLM_TEMPERATURE",
            os.getenv("LLM_TEMPERATURE"),
            default=0.4,
            minimum=0.0,
            maximum=2.0,
        ),
        log_level=log_level,
        llm_fallbacks=_load_fallback_providers(),
        google_cse_api_key=os.getenv("GOOGLE_CSE_API_KEY", "").strip(),
        google_cse_cx=os.getenv("GOOGLE_CSE_CX", "").strip(),
    )
