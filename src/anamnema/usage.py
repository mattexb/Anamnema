"""The day's real-use numbers of the hooks, read from the memory log.

Ported from the source project (7b8d1c9, alignment feature 14, 2026-11-28): ``usage.py`` and the hooks'
log lines of ``cli/hook_events.py``. Before tuning recall, the memory needs measured numbers:
how long the hooks take, how often they are skipped or fail, and how much context they add. Each
hook run appends one line to the log file the recall deployment names (``log_file``; none, no
log); ``usage`` reads one local day of it. No model call, no store access.

Anamnema keeps each extraction window's metrics in its batch journal rather than in this log,
so the extraction and model-stage parts of the source project's report are read there, not here.
"""

import os
import re
import statistics
from collections import defaultdict
from collections.abc import Iterable
from datetime import date, datetime
from pathlib import Path
from typing import Any

LINE = re.compile(r"^(\d{4}-\d{2}-\d{2}) (\d{2}:\d{2}:\d{2}) \[(\w+)\] (.*)$")
HOOK_DONE = re.compile(r"^hook (\S+) session=\S+ context_chars=(\d+)(?: ms=(\d+))?$")
HOOK_SKIPPED = re.compile(r"^hook (\S+) session=\S+ skipped: ")
HOOK_FAILED = re.compile(r"^hook (\S+) (?:session=\S+ )?failed: (.*)$")
TIMEOUT = "timed out"


def hook_line(log: Path, event: str, session: str, outcome: tuple[int, int, str]) -> None:
    """Append one hook run: its context size and time, or why it was skipped or failed."""
    chars, ms, problem = outcome
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    plain = " ".join(problem.split())
    if plain.endswith("skipped") or " skipped: " in plain:
        message = f"hook {event} session={session} skipped: {plain}"
    elif plain:
        message = f"hook {event} session={session} failed: {plain}"
    else:
        message = f"hook {event} session={session} context_chars={chars} ms={ms}"
    log.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # The log names sessions: private, as the delivery log.
    descriptor = os.open(log, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "a", encoding="utf-8") as handle:
        handle.write(f"{stamp} [{'WARNING' if problem else 'INFO'}] {message}\n")


def day_lines(lines: Iterable[str], day: date) -> Iterable[tuple[str, str]]:
    """The (level, message) of every log line written on this local day."""
    stamp = day.isoformat()
    for line in lines:
        found = LINE.match(line.rstrip("\n"))
        if found and found.group(1) == stamp:
            yield found.group(3), found.group(4)


def _spread(values: list[int]) -> dict[str, float]:
    """Median, 90th percentile and maximum of the timings an event recorded (never empty: an
    event enters ``hook_ms`` only with its first timing)."""
    ordered = sorted(values)
    p90 = ordered[min(len(ordered) - 1, int(round(0.9 * (len(ordered) - 1))))]
    return {"median": statistics.median(ordered), "p90": p90, "max": ordered[-1]}


def usage_record(lines: Iterable[str], day: date) -> dict[str, Any]:
    """The day's hook numbers from the log lines."""
    hooks: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"done": 0, "skipped": 0, "timeouts": 0, "failed": 0, "context_chars": 0}
    )
    hook_ms: dict[str, list[int]] = defaultdict(list)
    for _level, message in day_lines(lines, day):
        if done := HOOK_DONE.match(message):
            event = hooks[done.group(1)]
            event["done"] += 1
            event["context_chars"] += int(done.group(2))
            if done.group(3) is not None:
                hook_ms[done.group(1)].append(int(done.group(3)))
        elif skipped := HOOK_SKIPPED.match(message):
            hooks[skipped.group(1)]["skipped"] += 1
        elif failed := HOOK_FAILED.match(message):
            key = "timeouts" if TIMEOUT in failed.group(2) else "failed"
            hooks[failed.group(1)][key] += 1
    for event, times in hook_ms.items():
        hooks[event]["ms"] = _spread(times)
    return {"day": day.isoformat(), "hooks": dict(hooks)}


def plain_line(record: dict[str, Any]) -> str:
    """One line a person can read."""
    hooks = record["hooks"]
    runs = sum(h["done"] for h in hooks.values())
    timeouts = sum(h["timeouts"] for h in hooks.values())
    failed = sum(h["failed"] for h in hooks.values())
    chars = sum(h["context_chars"] for h in hooks.values())
    return (
        f"{record['day']}: {runs} hook runs, {timeouts} timed out, {failed} failed; "
        f"{chars} characters of context added"
    )
