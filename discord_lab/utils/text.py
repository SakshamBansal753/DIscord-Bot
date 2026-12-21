"""Text validation and Discord message formatting helpers."""

from __future__ import annotations

import re

DISCORD_MESSAGE_LIMIT = 2000
MAX_PROMPT_LENGTH = 2000

_SEPARATOR_CELL_RE = re.compile(r"^:?-{2,}:?$")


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


def _split_table_row(line: str) -> list[str] | None:
    stripped = line.strip()
    if "|" not in stripped:
        return None
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    cells = [cell.strip() for cell in stripped.split("|")]
    return cells if len(cells) >= 2 else None


def _is_separator_row(line: str, expected_cols: int | None = None) -> bool:
    cells = _split_table_row(line)
    if not cells:
        return False
    if expected_cols is not None and len(cells) != expected_cols:
        return False
    return all(_SEPARATOR_CELL_RE.match(cell.replace(" ", "")) for cell in cells)


def _format_table_block(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Convert a parsed Markdown table into clean Discord bullet cards."""
    clean_headers = [h.strip("*` ") for h in headers]
    out: list[str] = []

    for row_idx, row in enumerate(rows, start=1):
        padded = row + [""] * max(0, len(clean_headers) - len(row))
        title = padded[0].strip() or f"Item {row_idx}"
        out.append(f"**{row_idx}. {title}**" if not title.startswith("**") else f"**{row_idx}.** {title}")
        for col_name, value in zip(clean_headers[1:], padded[1:]):
            val = value.strip()
            if not val or val in {"-", "—", "–", "N/A"}:
                continue
            label = col_name or "Detail"
            out.append(f"• **{label}:** {val}")
        out.append("")

    if out and out[-1] == "":
        out.pop()
    return out


def format_for_discord(text: str) -> str:
    """Convert Markdown pipe tables into Discord-friendly bullet cards (outside code blocks)."""
    lines = text.splitlines()
    result: list[str] = []
    in_code_block = False
    i = 0

    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            in_code_block = not in_code_block
            result.append(line)
            i += 1
            continue

        if not in_code_block and i + 1 < len(lines):
            headers = _split_table_row(line)
            if headers and _is_separator_row(lines[i + 1], len(headers)):
                i += 2
                rows: list[list[str]] = []
                while i < len(lines):
                    row_cells = _split_table_row(lines[i])
                    if row_cells is None or _is_separator_row(lines[i]):
                        break
                    rows.append(row_cells)
                    i += 1
                if rows:
                    result.extend(_format_table_block(headers, rows))
                continue

        result.append(line)
        i += 1

    return "\n".join(result)


def split_discord_message(
    text: str,
    max_len: int = DISCORD_MESSAGE_LIMIT,
) -> list[str]:
    """Format for Discord and split text into chunks within Discord's character limit."""
    if max_len < 50:
        raise ValueError("max_len must be at least 50 characters.")

    normalized = format_for_discord(text).strip()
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
