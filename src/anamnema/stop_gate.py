"""When the to-check batch may be shown at a turn end, read from the session's own transcript.

The batch waits in two cases, both observable:

- **a watched job**: a finite job this session started and has not been told has ended: a
  background command ("Command running in background with ID: X") or a Monitor ("Monitor started
  (task X"), until a task notification for X arrives or the task is stopped. A launch older than
  ``check_task_stale_hours`` with no end notice no longer delays the batch; it is listed as
  unreconciled. A detached service (a systemd unit, a server) is never a launch here, so it never
  defers checks forever.
- **the turn that answers the owner's go**: the owner's last own message holds a go word as whole
  words in its first words, outside quotes and code (``check_go_words``); quoted text never counts.

An explicit stop or pause from the owner wins over the batch: the Stop hook never runs while a
turn is already held open, and a block only points at a file.

Ported from the source project stopgate.py (7b8d1c9, alignment feature 3, 2026-11-28), unchanged but
for the quote filter, which is Anamnema's ``own_words``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

from anamnema.recall_hook import own_words

# A launch is the harness's own answer to the launching call, so it opens the tool result; the same
# words inside other output (a command printing a transcript line) are not a launch.
LAUNCHED = (
    re.compile(r"^Command running in background with ID: (\w+)"),
    re.compile(r"^Monitor started \(task (\w+)"),
)
ENDED = (
    re.compile(r"<task-id>(\w+)</task-id>(?:(?!<task-id>).)*?<status>(?:completed|failed|killed)"),
    re.compile(r"<task-id>(\w+)</task-id>(?:(?!<task-id>).)*?(?:stream ended|expired)"),
    re.compile(r"Successfully stopped task: (\w+)"),
)
WORDS = re.compile(r"[a-z']+")
CODE = re.compile(r"`[^`]*`")
TAIL_BYTES = 4_000_000
# The most a first read takes, from the end: a session's transcript reached 499 MB (2026-11-03).
FIRST_SCAN_BYTES = 32_000_000
# Lines worth parsing: a launch answer, a notification, a stopped task; an owner's message.
MARKERS = (
    b"Command running in background with ID:",
    b"Monitor started (task",
    b"<task-id>",
    b"Successfully stopped task:",
)
# A cheap pre-filter only: the JSON may be written compact or spaced, so the value alone.
OWNER_MARKER = b'"user"'


@dataclass
class Gate:
    """Whether the batch may be shown now, and what the transcript showed."""

    open: bool
    waiting_on: list[str] = field(default_factory=list[str])
    unreconciled: list[str] = field(default_factory=list[str])
    go_turn: bool = False


def _dict(value: object) -> dict[str, Any]:
    """A JSON object, or an empty one."""
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _list(value: object) -> list[object]:
    """A JSON array, or an empty one."""
    return cast(list[object], value) if isinstance(value, list) else []


def _text(entry: dict[str, Any]) -> str:
    """Every string inside one user-side entry (tool results and notifications), joined. The
    synth's own entries are never read: code or text it writes may quote a launch line.
    """
    if entry.get("type") == "attachment":
        # A task notification is stored as a queued command's prompt (Claude Code 2.1.x).
        return str(_dict(entry.get("attachment")).get("prompt") or "")
    if entry.get("type") != "user":
        return ""
    found: list[str] = []

    def walk(value: object) -> None:
        if isinstance(value, str):
            found.append(value)
            return
        for item in [*_dict(value).values(), *_list(value)]:
            walk(item)

    walk(entry.get("message"))
    return "\n".join(found)


def _results(entry: dict[str, Any]) -> list[str]:
    """The text of each tool result in a user entry, as the harness returned it."""
    if entry.get("type") != "user":
        return []
    content: object = _dict(entry.get("message")).get("content")
    found: list[str] = []
    for part in map(_dict, _list(content)):
        if part.get("type") != "tool_result":
            continue
        value: object = part.get("content")
        if isinstance(value, str):
            found.append(value)
        else:
            found += [str(_dict(v).get("text", "")) for v in _list(value) if _dict(v)]
    return found


def _owner_text(entry: dict[str, Any]) -> str | None:
    """The owner's own typed message, or None for tool results and system entries."""
    if entry.get("type") != "user" or entry.get("isMeta"):
        return None
    content: object = _dict(entry.get("message")).get("content")
    if isinstance(content, str):
        text = content
    elif _list(content):
        parts = [
            str(p.get("text", "")) for p in map(_dict, _list(content)) if p.get("type") == "text"
        ]
        if not parts:
            return None
        text = "\n".join(parts)
    else:
        return None
    if text.lstrip().startswith(("<", "/", "[SYSTEM", "Another Claude session")):
        return None
    return text


def is_go(text: str, words: tuple[str, ...], window: int) -> bool:
    """A go: one of ``words`` as whole words within the first ``window`` words of the owner's
    own text, after quoted text and code are taken out.
    """
    request = own_words(CODE.sub(" ", text))
    head = WORDS.findall(request.lower())[:window]
    joined = f" {' '.join(head)} "
    return any(f" {phrase} " in joined for phrase in words)


def read_gate(
    transcript: Path,
    words: tuple[str, ...],
    window: int,
    stale_hours: float,
    now: datetime,
    cache: Path | None = None,
) -> Gate:
    """Read the transcript: open launches, unreconciled ones, and whether this turn is a go.

    The whole transcript is never read: at 499 MB it took 4.5-5 s and the Stop hook missed its
    deadline.
    ``cache`` keeps what was found and where the last read ended, so each turn reads only what
    the transcript gained since; without one, or on the first read, only the last
    ``FIRST_SCAN_BYTES`` are read (a launch older than that is past ``stale_hours`` anyway).
    Only lines carrying a marker are parsed. The owner's last message is read from the tail. An
    unreadable transcript opens the gate: the batch must never be withheld for good because a
    file could not be read.
    """
    try:
        size = transcript.stat().st_size
        seen = _load_seen(cache, transcript, size)
        with transcript.open("rb") as handle:
            handle.seek(seen.offset)
            fresh = handle.read(size - seen.offset)
            handle.seek(max(0, size - TAIL_BYTES))
            tail = handle.read(TAIL_BYTES)
    except OSError:
        return Gate(open=True)
    if seen.offset and not seen.aligned:
        fresh = fresh[fresh.find(b"\n") + 1 :]  # a first read starts mid-line: skip to the next
    complete = fresh.rfind(b"\n") + 1  # a line still being written waits for the next read
    _scan(fresh[:complete], seen.launched, seen.ended)
    seen.offset = size - (len(fresh) - complete)
    _save_seen(cache, transcript, seen)
    # Transcript times end in Z; compare on the shared second-resolution prefix.
    cutoff = (now - timedelta(hours=stale_hours)).strftime("%Y-%m-%dT%H:%M:%S")
    running = {t: at for t, at in seen.launched.items() if t not in seen.ended}
    waiting = sorted(t for t, at in running.items() if at >= cutoff)
    stale = sorted(t for t, at in running.items() if at < cutoff)
    last_owner = _last_owner(tail)
    go_turn = bool(last_owner) and is_go(last_owner, words, window)
    return Gate(not waiting and not go_turn, waiting, stale, go_turn)


@dataclass
class _Seen:
    """What earlier reads of one transcript found, and the byte where the last one ended."""

    offset: int
    aligned: bool
    launched: dict[str, str] = field(default_factory=dict[str, str])
    ended: set[str] = field(default_factory=set[str])


def _load_seen(cache: Path | None, transcript: Path, size: int) -> _Seen:
    """The cached reading of this transcript; a fresh start at the last ``FIRST_SCAN_BYTES``
    when there is none, it belongs to another file, or the file shrank.
    """
    start = _Seen(offset=max(0, size - FIRST_SCAN_BYTES), aligned=size <= FIRST_SCAN_BYTES)
    if cache is None or not cache.is_file():
        return start
    try:
        raw = json.loads(cache.read_text(encoding="utf-8"))
        offset = int(raw["offset"])
        if raw.get("transcript") != str(transcript) or offset > size:
            return start
        return _Seen(offset, True, dict(raw["launched"]), set(raw["ended"]))
    except OSError, ValueError, KeyError, TypeError:
        return start


def _save_seen(cache: Path | None, transcript: Path, seen: _Seen) -> None:
    """Keep the reading for the next turn; a cache that cannot be written only costs a re-read
    of the last ``FIRST_SCAN_BYTES`` next time.
    """
    if cache is None:
        return
    record = {
        "transcript": str(transcript),
        "offset": seen.offset,
        "launched": seen.launched,
        "ended": sorted(seen.ended),
    }
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(record), encoding="utf-8")
    except OSError:
        return


def _note_launches(entry: Any, launched: dict[str, str]) -> None:
    """Record, by first sight, each launch this entry's results report."""
    for result in _results(entry):
        for pattern in LAUNCHED:
            match = pattern.match(result)
            if match:
                launched.setdefault(match[1], str(entry.get("timestamp") or ""))


def _scan(raw: bytes, launched: dict[str, str], ended: set[str]) -> None:
    """Add the launches and ends found in these whole lines."""
    for line in raw.splitlines():
        if not any(marker in line for marker in MARKERS):
            continue
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        text = _text(entry)
        _note_launches(entry, launched)
        for pattern in ENDED:
            ended.update(pattern.findall(text.replace("\n", " ")))


def _last_owner(tail: bytes) -> str:
    """The owner's last own message in the tail of a transcript, or ""."""
    last = ""
    for line in tail.splitlines():
        if OWNER_MARKER not in line:
            continue
        try:
            owner = _owner_text(json.loads(line))
        except ValueError:
            continue
        if owner is not None:
            last = owner
    return last


def utc_now() -> datetime:
    """The current time in UTC."""
    return datetime.now(UTC)
