"""Safe structured logging setup with automatic secret redaction."""

from __future__ import annotations

import logging
import re
import sys
from typing import Iterable

_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE)
_OPENAI_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")
_GROQ_KEY_RE = re.compile(r"\bgsk_[A-Za-z0-9_-]{16,}\b")
_GEMINI_KEY_RE = re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b")
_DISCORD_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{25,}\b")


class SecretRedactionFilter(logging.Filter):
    """Logging filter that masks known secrets and token patterns."""

    def __init__(self, secrets: Iterable[str] = ()) -> None:
        super().__init__()
        # Ignore very short strings to avoid masking ordinary words.
        self._secrets = [s for s in secrets if s and len(s) >= 8]

    def redact(self, text: str) -> str:
        """Replace known secret values and token-like patterns with [REDACTED]."""
        result = text
        for secret in self._secrets:
            if secret in result:
                result = result.replace(secret, "[REDACTED]")
        result = _BEARER_RE.sub(r"\1[REDACTED]", result)
        result = _OPENAI_KEY_RE.sub("sk-[REDACTED]", result)
        result = _GROQ_KEY_RE.sub("gsk_[REDACTED]", result)
        result = _GEMINI_KEY_RE.sub("AIza[REDACTED]", result)
        result = _DISCORD_TOKEN_RE.sub("[REDACTED_DISCORD_TOKEN]", result)
        return result

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = self.redact(record.msg)
        if record.args:
            if isinstance(record.args, tuple):
                record.args = tuple(
                    self.redact(arg) if isinstance(arg, str) else arg
                    for arg in record.args
                )
            elif isinstance(record.args, dict):
                record.args = {
                    k: self.redact(v) if isinstance(v, str) else v
                    for k, v in record.args.items()
                }
        if record.exc_text:
            record.exc_text = self.redact(record.exc_text)
        return True


def setup_logging(level: str = "INFO", secrets: Iterable[str] = ()) -> SecretRedactionFilter:
    """Configure root logging with secret redaction and return the filter."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    redactor = SecretRedactionFilter(secrets=secrets)

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(numeric_level)
    handler.addFilter(redactor)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )

    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.handlers.clear()
    root.addHandler(handler)

    # Reduce noisy third-party debug chatter unless explicitly requested.
    logging.getLogger("discord.http").setLevel(max(numeric_level, logging.WARNING))
    logging.getLogger("httpx").setLevel(max(numeric_level, logging.WARNING))
    logging.getLogger("httpcore").setLevel(max(numeric_level, logging.WARNING))

    return redactor
