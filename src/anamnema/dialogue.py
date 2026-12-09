"""What a prompt means beyond its own words: the dialogue before it, and what it quotes.

A follow-up such as "yes, fix it" needs its antecedent, so a prompt's search can weigh the
request in the prompt's own words with a bounded slice of the recent dialogue; quoted and pasted
text counts with the dialogue, not with the request. No model call.

The transcript is Claude Code's session JSONL: dialogue is a ``user`` entry whose content is a
plain string (not ``isMeta``, not an ``<...>`` envelope such as a task notification or a command)
and an ``assistant`` entry's ``text`` blocks; tool calls, tool results, thinking and bookkeeping
entries are not dialogue.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import cast

ENVELOPE = "<"
SKIP_FLAGS = ("isMeta", "isSidechain", "isCompactSummary")
BLOCK_BYTES = 65536
FENCED = re.compile(r"```(?:(?!```)(?!\n\Z).)*(?:```|$)", re.DOTALL)
QUOTED_LINE = re.compile(r"^\s*>.*$", re.MULTILINE)
QUOTED_SPAN = re.compile(r"\"[^\"\n]+\"|“[^”\n]+”")


def split_quoted(prompt: str) -> tuple[str, str]:
    """The request in the prompt's own words, and what it quotes, one quote per line."""
    quoted: list[str] = []

    def keep(match: re.Match[str]) -> str:
        quoted.append(match.group(0).strip('`"“”> \n'))
        return " "

    request = FENCED.sub(keep, prompt)
    request = QUOTED_LINE.sub(keep, request)
    request = QUOTED_SPAN.sub(keep, request)
    return " ".join(request.split()), "\n".join(q for q in quoted if q)


def recent_dialogue(path: Path, messages: int, characters: int, max_bytes: int) -> list[str]:
    """The last ``messages`` dialogue messages of the transcript, oldest first, within
    ``characters`` in all; at most ``max_bytes`` of the file's end is read. An unreadable or
    missing transcript has no dialogue.
    """
    if messages <= 0 or characters <= 0 or not path.is_file():
        return []
    found: list[str] = []
    try:
        for line in _lines_from_end(path, max_bytes):
            text = _dialogue_text(line)
            if not text or (found and found[-1] == text):
                continue
            found.append(text)
            if len(found) >= messages:
                break
    except OSError:
        return []
    kept: list[str] = []
    used = 0
    for text in found:
        if used + len(text) > characters:
            text = text[: max(characters - used, 0)]
        if not text:
            break
        kept.append(text)
        used += len(text)
    return kept[::-1]


def _dialogue_text(line: bytes) -> str:
    try:
        raw: object = json.loads(line)
    except ValueError:
        return ""
    if not isinstance(raw, dict):
        return ""
    entry = cast(dict[str, object], raw)
    if any(entry.get(flag) for flag in SKIP_FLAGS):
        return ""
    message = entry.get("message")
    content = cast(dict[str, object], message).get("content") if isinstance(message, dict) else None
    if entry.get("type") == "user" and isinstance(content, str):
        text = content.strip()
        return "" if text.startswith(ENVELOPE) else text
    if entry.get("type") == "assistant" and isinstance(content, list):
        blocks = [
            cast(dict[str, object], b) for b in cast(list[object], content) if isinstance(b, dict)
        ]
        parts = [str(b.get("text", "")) for b in blocks if b.get("type") == "text"]
        return "\n".join(part for part in parts if part).strip()
    return ""


def _lines_from_end(path: Path, max_bytes: int) -> Iterator[bytes]:
    """Whole lines of the file's last ``max_bytes``, newest first, a block at a time, so a long
    transcript is read only as far back as the dialogue needs."""
    with path.open("rb") as handle:
        handle.seek(0, os.SEEK_END)
        position = handle.tell()
        start = max(position - max_bytes, 0)
        tail = b""
        while position > start:
            size = min(BLOCK_BYTES, position - start)
            position -= size
            handle.seek(position)
            lines = (handle.read(size) + tail).split(b"\n")
            tail = lines.pop(0)
            for line in reversed(lines):
                if line.strip():
                    yield line
        if start == 0 and tail.strip():
            yield tail
