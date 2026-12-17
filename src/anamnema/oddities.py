"""What the memory did oddly, said at a review stop and kept as a log.

With ``oddity_report`` on in the turn review policy, the review stop (one every
``review_every_turns`` turns) also asks what the memory did oddly since the last one: an outdated
note delivered, a card about the wrong person, a concept firing on the wrong action, a briefing
missing the obvious. ``anamnema oddity`` appends each answer as one JSON line to
``oddity_log_file`` in the deployment's own state folder (append-only: nothing written is
rewritten, and a crash costs at most the last line); ``anamnema oddities`` counts them by kind and
ISO week, newest first, so a pattern shows over time. Kinds are an open list.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from anamnema.installed import needs
from anamnema.recall_hook import recall_deployment
from anamnema.setup_config import SetupError

UNSAFE = re.compile(r"[^a-z0-9]+")
EXAMPLES = (
    "an outdated note delivered, a card about the wrong person, a concept firing on the wrong "
    "action, a briefing missing the obvious"
)


def kind_slug(kind: str) -> str:
    """The kind as a lowercase slug: 'Pushed outdated' and 'pushed-outdated' count as one."""
    slug = UNSAFE.sub("-", kind.strip().lower()).strip("-")
    if not slug:
        raise SetupError("an oddity needs a kind, a few words naming what sort of oddity it is")
    return slug


def append(path: Path, entry: dict[str, Any]) -> dict[str, Any]:
    """Append one oddity as a JSON line; return the line as written.

    Raises:
        SetupError: When ``what`` is blank or the kind names nothing.
    """
    if not str(entry.get("what") or "").strip():
        raise SetupError("an oddity needs what happened (--what)")
    line = {**entry, "kind": kind_slug(str(entry.get("kind") or ""))}
    # The log can hold recalled private material, so it is the owner's only (Elian,
    # 2026-12-03); a failed write is said, never lost silently.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Never through a symlink, and tightened on the open file itself, so a log that was
        # already there with looser modes becomes the owner's only too (Elian).
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW
        descriptor = os.open(path, flags, 0o600)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError as exc:
        raise SetupError(f"the oddity was not logged: {path}: {exc}") from exc
    return line


def entries(path: Path) -> list[dict[str, Any]]:
    """Every oddity logged, oldest first; a line that does not parse counts as unreadable."""
    if not path.exists():
        return []
    found: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        try:
            item = json.loads(raw)
        except json.JSONDecodeError:
            found.append({"kind": "unreadable-line", "at": ""})
            continue
        if isinstance(item, dict):
            found.append(cast(dict[str, Any], item))
    return found


def week(at: str) -> str:
    """The ISO week of a timestamp, as 2026-W49; 'undated' when it does not parse."""
    try:
        year, number, _ = datetime.fromisoformat(at).isocalendar()
    except ValueError:
        return "undated"
    return f"{year}-W{number:02d}"


def summary(path: Path) -> dict[str, Any]:
    """The counts by kind, and by kind within each week, newest week first."""
    logged = entries(path)
    weeks: dict[str, Counter[str]] = {}
    for item in logged:
        weeks.setdefault(week(str(item.get("at") or "")), Counter())[str(item.get("kind"))] += 1
    return {
        "log": str(path),
        "total": len(logged),
        "by_kind": dict(Counter(str(item.get("kind")) for item in logged).most_common()),
        "by_week": {w: dict(weeks[w].most_common()) for w in sorted(weeks, reverse=True)},
    }


def prompt() -> str:
    """The review stop's question: the one review answer that belongs in the reply."""
    return (
        "Memory: name anything the memory did oddly since the last review ("
        + EXAMPLES
        + '): one `anamnema oddity --kind <kind> --what "..." [--note <id>]` '
        "per oddity, and list them in the reply under the line `Memory oddities:`, exactly so and "
        "on its own, one `- ` item each (this is the one review answer that is not "
        "housekeeping). "
        "Say what happened in a few words and name the note by its id; never copy a "
        "note's text. Nothing odd: write nothing about it, and never invent one."
    )


def add_oddity_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema oddity --kind K --what TEXT [--note ID] [--deployment FILE]``."""
    parser.add_argument("--deployment", type=Path, help="default: the installed recall deployment")
    needs(parser, "deployment")
    parser.add_argument("--kind", required=True, help="what sort of oddity, a few words")
    parser.add_argument("--what", required=True, help="what happened, self-contained")
    parser.add_argument(
        "--note", action="append", default=[], help="a note it concerns (repeatable)"
    )
    parser.add_argument("--session", help="the session it happened in (default: environment)")
    parser.add_argument("--review-policy", type=Path)


def add_oddities_arguments(parser: argparse.ArgumentParser) -> None:
    """``anamnema oddities [--deployment FILE] [--review-policy F]``."""
    parser.add_argument("--deployment", type=Path, help="default: the installed recall deployment")
    needs(parser, "deployment")
    parser.add_argument("--review-policy", type=Path)


def _log_path(args: argparse.Namespace) -> tuple[Path, str, str]:
    """The log file, the instance and the session variable, from the deployment and policy."""
    from anamnema.turn_review import turn_review_policy

    policy = turn_review_policy(args.review_policy)
    deployment = recall_deployment(args.deployment)
    if deployment.state_dir is None:
        raise SetupError("oddities need the deployment's state_dir")
    return (
        deployment.state_dir / policy.oddity_log_file,
        deployment.instance,
        policy.oddity_session_env,
    )


def run_oddity(args: argparse.Namespace) -> dict[str, Any]:
    """Append one oddity to the deployment's log and answer with the line as written."""
    path, instance, session_env = _log_path(args)
    entry = {
        "at": datetime.now(UTC).isoformat(),
        "instance": instance,
        "session": args.session or (os.environ.get(session_env, "") if session_env else ""),
        "kind": args.kind,
        "what": args.what.strip(),
        "notes": list(args.note),
    }
    return {"logged": append(path, entry), "log": str(path)}


def run_oddities(args: argparse.Namespace) -> dict[str, Any]:
    """The counts by kind and week, newest week first."""
    path, _, _ = _log_path(args)
    return summary(path)
