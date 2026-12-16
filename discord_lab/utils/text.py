"""Text validation and Discord message formatting helpers."""

from __future__ import annotations

DISCORD_MESSAGE_LIMIT = 2000
MAX_PROMPT_LENGTH = 2000


def sanitize_user_prompt(prompt: str, max_length: int = MAX_PROMPT_LENGTH) -> str:
    """Validate and normalize a user prompt before sending it to an LLM."""
    cleaned = prompt.replace("\x00", "").strip()
    if not cleaned:
        raise ValueError("Please enter a non-empty question or prompt.")
    if len(cleaned) > max_length:
        raise ValueError(
            f"Your prompt is too long ({len(cleaned)} characters). "
            f"Please keep it under {max_length} characters."
        )
    return cleaned


def split_discord_message(
    text: str,
    max_len: int = DISCORD_MESSAGE_LIMIT,
) -> list[str]:
    """Split text into chunks within Discord's character limit, preserving code fences."""
    if max_len < 50:
        raise ValueError("max_len must be at least 50 characters.")

    normalized = text.strip()
    if not normalized:
        return ["(No response generated.)"]
    if len(normalized) <= max_len:
        return [normalized]

    chunks: list[str] = []
    remaining = normalized
    open_fence: str | None = None

    while remaining:
        prefix = f"{open_fence}\n" if open_fence else ""
        # Reserve room for a closing ``` if a fence remains open at the split.
        budget = max_len - len(prefix) - 4
        if len(remaining) + len(prefix) <= max_len:
            chunks.append(prefix + remaining)
            break

        candidate = remaining[:budget]
        split_at = _find_split_index(candidate)
        piece = remaining[:split_at].rstrip()
        remaining = remaining[split_at:].lstrip("\n")

        if not piece:
            piece = remaining[:budget]
            remaining = remaining[budget:]

        chunk_body = prefix + piece
        open_fence = _track_open_fence(chunk_body)
        if open_fence:
            chunk_body = chunk_body + "\n```"

        chunks.append(chunk_body)

    return chunks


def _find_split_index(candidate: str) -> int:
    """Choose a natural split boundary near the end of candidate."""
    min_cut = max(1, len(candidate) // 2)
    for sep in ("\n\n", "\n", ". ", " "):
        idx = candidate.rfind(sep)
        if idx >= min_cut:
            return idx + (1 if sep == ". " else len(sep))
    return len(candidate)


def _track_open_fence(text: str) -> str | None:
    """Return the active opening markdown fence (e.g. '```python') if unclosed."""
    current_fence: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            if current_fence is None:
                current_fence = stripped
            else:
                current_fence = None
    return current_fence
