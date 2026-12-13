"""``anamnema usage`` and the hooks' timed runs (``usage``).

A hook run through the command line is timed here and logged
when its recall deployment names a ``log_file``; the hook itself is unchanged.
"""

import argparse
import io
import json
import sys
import time
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, TextIO, cast

from anamnema.recall_hook import recall_deployment
from anamnema.setup_config import SetupError
from anamnema.usage import hook_line, plain_line, usage_record

PROBLEMS = (" skipped", "not reset", "not judged")


def add_usage(parser: argparse.ArgumentParser) -> None:
    """``anamnema usage --log-file FILE [--day YYYY-MM-DD]``."""
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--day", help="a local day (default: today)")


def run_usage(args: argparse.Namespace) -> dict[str, Any]:
    """The day's hook numbers, with one plain line."""
    day = date.fromisoformat(args.day) if args.day else date.today()
    try:
        lines = args.log_file.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise SetupError(f"usage: the log cannot be read: {exc}") from exc
    record = usage_record(lines, day)
    return {**record, "line": plain_line(record)}


def timed_hook(
    args: argparse.Namespace,
    event: str,
    runner: Callable[[argparse.Namespace, TextIO], dict[str, Any]],
    stream: TextIO,
    bound: int,
) -> dict[str, Any]:
    """Run one hook, then log its context size and time, or its problem; a log that cannot
    be written never changes the hook's answer. At most the hook's own input bound and one byte
    more is read, so the hook still sees an overlong input and refuses it."""
    raw = stream.read(bound + 1)
    started = time.monotonic()
    answer = runner(args, io.StringIO(raw))
    ms = round((time.monotonic() - started) * 1000)
    try:
        deployment = recall_deployment(args.deployment)
    except SetupError:
        return answer
    if deployment.log_file is None:
        return answer
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = {}
    session = (
        str(cast(dict[str, Any], payload).get("session_id") or "-")
        if isinstance(payload, dict)
        else "-"
    )
    output = cast(dict[str, Any], answer.get("hookSpecificOutput") or {})
    context = str(output.get("additionalContext") or answer.get("reason") or "")
    message = str(answer.get("systemMessage") or "")
    problem = message if any(word in message for word in PROBLEMS) else ""
    try:
        hook_line(deployment.log_file, event, session, (len(context), ms, problem))
    except OSError as exc:
        print(f"usage log not written: {exc}", file=sys.stderr)
    return answer


def hook_bound(args: argparse.Namespace) -> int:
    """The input bound of the hook this command runs, from its own policy; an unreadable
    policy gives the packaged bound, and the hook then reports the policy itself."""
    from anamnema.action_hook import action_hook_policy

    if args.command == "action-hook":
        try:
            return action_hook_policy(getattr(args, "action_policy", None)).max_input_bytes
        except SetupError:
            return action_hook_policy(None).max_input_bytes

    from anamnema.recall_hook import recall_policy
    from anamnema.result_hook import result_hook_policy
    from anamnema.turn_review import turn_review_policy
    from anamnema.window_hook import window_hook_policy

    loaders: dict[str, tuple[Callable[[Path | None], Any], str]] = {
        "recall-hook": (recall_policy, "recall_policy"),
        "result-hook": (result_hook_policy, "result_policy"),
        "window-hook": (window_hook_policy, "window_policy"),
        "review-hook": (turn_review_policy, "review_policy"),
    }
    loader, option = loaders[args.command]
    try:
        return int(loader(getattr(args, option, None)).max_input_bytes)
    except SetupError:
        return int(loader(None).max_input_bytes)
