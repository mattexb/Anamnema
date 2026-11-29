"""``anamnema windows``: a session's closed windows, or only those around one.

Ported from the source project (7b8d1c9, alignment feature 15, 2026-11-28): ``windows --around --span``
(cli/notes.py run_windows). ``--around KEY`` keeps that window and ``--span`` windows each side
of it; the default span is ``config/windows.json``. Reads the transcript only: no store, no model.
"""

import argparse
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

from pydantic import Field, ValidationError

from anamnema.ingest_config import archive_settings
from anamnema.processing import prepare
from anamnema.setup_config import SetupError, StrictModel
from anamnema.substrates.claude import ClaudeAdapter


class WindowsPolicy(StrictModel):
    """How many windows each side of ``--around`` are listed when ``--span`` is not given."""

    span: int = Field(ge=0)


def windows_policy(path: Path | None = None) -> WindowsPolicy:
    """The packaged policy, or the operator's own file."""
    try:
        text = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/windows.json").read_text(encoding="utf-8")
        )
        return WindowsPolicy.model_validate_json(text)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid windows policy ({type(exc).__name__})") from exc


def add_windows(parser: argparse.ArgumentParser) -> None:
    """``anamnema windows --file F --instance I --session S [--around KEY [--span N]]``."""
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--instance", required=True, help="assistant instance owning the source")
    parser.add_argument("--session", required=True, help="explicit native session identity")
    parser.add_argument("--archive-config", type=Path, help="complete nonsecret archive policy")
    parser.add_argument("--windows-config", type=Path, help="complete nonsecret windows policy")
    parser.add_argument("--closed", action="store_true", help="attest the session has ended")
    parser.add_argument("--around", help="only the windows around this window key")
    parser.add_argument("--span", type=int, help="windows each side of --around")


def run_windows(args: argparse.Namespace) -> dict[str, Any]:
    """Every closed window of the session with its source lines, or the ones around one."""
    if args.span is not None and (args.around is None or args.span < 0):
        raise SetupError("--span needs --around and is never negative")
    snapshot = ClaudeAdapter(archive_settings(args.archive_config)).read(
        args.file, args.instance, args.session, closed=args.closed
    )
    listed: list[dict[str, Any]] = []
    for window in prepare(snapshot).windows:
        report = cast(dict[str, Any], window.report())
        lines = [row["line"] for row in cast(list[dict[str, Any]], report["records"])]
        listed.append(
            {
                "key": report["key"],
                "boundary_kind": report["boundary_kind"],
                "boundary_line": report["boundary_line"],
                "first_line": min(lines) if lines else None,
                "last_line": max(lines) if lines else None,
                "records": len(lines),
            }
        )
    if args.around:
        keys = [window["key"] for window in listed]
        if args.around not in keys:
            raise SetupError(f"window {args.around} is not in session {args.session}")
        center = keys.index(args.around)
        span = windows_policy(args.windows_config).span if args.span is None else args.span
        listed = listed[max(0, center - span) : center + span + 1]
    return {"session": args.session, "windows": listed}
