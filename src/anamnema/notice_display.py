"""The memory's notices on the owner's screen, in one colour; everything else stays as it is.

Two roads reach the screen. What a hook says itself travels in its ``systemMessage`` and is
coloured once, where the command prints its answer (``coloured``). What the assistant writes for
the memory (the oddity list, the housekeeping line) is coloured by ``anamnema display-hook`` on
Claude Code's ``MessageDisplay`` event, whose ``displayContent`` replaces only what is drawn: the
transcript, the assistant's own copy and every stored note keep the plain text.

The client waits for this hook before it draws each batch of lines, so the module uses the standard
library alone and the light entry point runs it without the rest of the package. A message comes in
batches: an oddity list still open at the end of one batch, or an open code fence, is kept in a
small file for the next. Any problem leaves the original text on the screen.

Only the interactive terminal is coloured. A print or SDK run hands ``displayContent`` to the
program that reads it, as its result, so there the hook changes nothing.
"""

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO, cast

EVENT = "MessageDisplay"
# Yellow (ANSI SGR 33) stands apart from the conversation and from the client's grey hook lines.
YELLOW = "\x1b[33m"
RESET = "\x1b[0m"
# The lines the assistant writes for the memory, as the review asks for them (``oddities.prompt``
# and the turn review policy's ``housekeeping_reply``), compared without case or markdown marks.
ODDITIES = "memory oddities"
HOUSEKEEPING = "memory housekeeping performed"
TERMINAL = ("CLAUDE_CODE_ENTRYPOINT", "cli")
MAX_INPUT = 4 * 1024 * 1024

SESSION = re.compile(r"[A-Za-z0-9-]{1,64}")
MARKS = re.compile(r"[*_#`]")
# What opens a line and must stay before the colour, or the client no longer sees a list or heading.
LEAD = re.compile(r"\s*(?:(?:[-*+]|\d+[.)]|#{1,6})\s+)?")
ITEM = re.compile(r"\s*(?:[-*+]|\d+[.)])\s+\S|\s+\S")
FENCE = re.compile(r"\s{0,3}(`{3,}|~{3,})")
CODE = re.compile(r"(`+)(.+?)\1")
BOLD = re.compile(r"\*\*(.+?)\*\*")
SPECIAL = re.compile(r"([\\`*_\[\]<>~])")


@dataclass(frozen=True)
class Open:
    """What one batch of a message leaves open for the next."""

    message: str = ""
    oddities: bool = False
    fence: str = ""


def paint(text: str) -> str:
    """``text`` in the notices' colour, reset at its end."""
    return YELLOW + text + RESET


def coloured(answer: object) -> object:
    """A command's answer with its ``systemMessage``, when it has one, all in the colour: line by
    line, so no line depends on the one before, and parts already painted are painted once."""
    if not isinstance(answer, dict):
        return answer
    given = cast(dict[str, object], answer)
    told = given.get("systemMessage")
    if not isinstance(told, str) or not told:
        return given
    plain = told.replace(YELLOW, "").replace(RESET, "")
    lines = (paint(line) if line.strip() else line for line in plain.split("\n"))
    return {**given, "systemMessage": "\n".join(lines)}


def _notice(body: str) -> str:
    """One line of the assistant's text in the colour. Code and bold marks are taken off, since
    the client ends the colour where it draws either; code keeps its characters as written."""
    lead = cast(re.Match[str], LEAD.match(body)).group()
    parts: list[str] = []
    at = 0
    text = body[len(lead) :]
    for code in CODE.finditer(text):
        parts += [BOLD.sub(r"\1", text[at : code.start()]), SPECIAL.sub(r"\\\1", code.group(2))]
        at = code.end()
    parts.append(BOLD.sub(r"\1", text[at:]))
    return lead + paint(BOLD.sub(r"\1", "".join(parts)))


def redraw(delta: str, before: Open) -> tuple[str, Open]:
    """The batch as it should be drawn, and what it leaves open."""
    oddities, fence = before.oddities, before.fence
    drawn: list[str] = []
    for line in delta.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        mark = FENCE.match(body)
        if fence:
            closing = mark is not None and mark.group(1).startswith(fence)
            fence = "" if closing and not body.strip(" `~") else fence
            drawn.append(line)
            continue
        words = MARKS.sub("", body).strip().casefold()
        if mark is not None:
            fence, oddities, notice = mark.group(1), False, False
        elif words.rstrip(":") == ODDITIES:
            oddities = notice = True
        elif words.rstrip(".") == HOUSEKEEPING:
            oddities, notice = False, True
        else:
            # The list goes on over blank lines, items and their indented rows; the first
            # ordinary line ends it.
            notice = oddities and ITEM.match(body) is not None
            oddities = oddities and (notice or not words)
        drawn.append(_notice(body) + line[len(body) :] if notice else line)
    return "".join(drawn), Open(before.message, oddities, fence)


def _load(path: Path, message: str) -> Open:
    """What the batch before left open, when it belongs to the same message."""
    try:
        found = Open(**json.loads(path.read_text(encoding="utf-8")))
    except OSError, ValueError, TypeError:
        return Open(message)
    return found if found.message == message else Open(message)


def _keep(path: Path, left: Open, final: bool) -> None:
    """Keep what is open for the next batch, or drop the file when nothing is."""
    if final or not (left.oddities or left.fence):
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags, 0o600), "w", encoding="utf-8") as stream:
        stream.write(json.dumps(asdict(left)))


def display(
    payload: dict[str, Any], folder: Path, environment: Mapping[str, str]
) -> dict[str, Any]:
    """The native answer: the batch redrawn, or nothing when it has no notice to colour."""
    variable, terminal = TERMINAL
    session, delta = str(payload.get("session_id") or ""), payload.get("delta")
    if (
        environment.get(variable) != terminal
        or payload.get("hook_event_name") != EVENT
        or not isinstance(delta, str)
        or not SESSION.fullmatch(session)
    ):
        return {}
    path = folder / f"{session}.display.json"
    drawn, left = redraw(delta, _load(path, str(payload.get("message_id") or "")))
    _keep(path, left, payload.get("final") is True)
    if drawn == delta:
        return {}
    return {"hookSpecificOutput": {"hookEventName": EVENT, "displayContent": drawn}}


def add_display_hook(parser: argparse.ArgumentParser) -> None:
    """``anamnema display-hook --state-dir FOLDER``."""
    parser.description = "Draw the memory's lines in its colour on Claude Code's MessageDisplay."
    parser.add_argument(
        "--state-dir", type=Path, required=True, help="where an open list waits for the next batch"
    )


def run_display_hook(args: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Never raises: on any problem the client draws the original text."""
    try:
        payload = json.loads(stream.read(MAX_INPUT))
        if not isinstance(payload, dict):
            return {}
        return display(cast(dict[str, Any], payload), args.state_dir, os.environ)
    except (OSError, ValueError) as exc:
        print(f"display ERROR: {exc}", file=sys.stderr)
        return {}
