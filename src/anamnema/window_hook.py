"""SessionStart after a compaction: the session's hook state starts a new context window.

Ported from the source project (7b8d1c9, alignment feature 4, 2026-11-28): ``hooks.py`` ``session_start``
on a compaction. The compaction took out of the context the notes brought, so they may come
again; the concept road's targets and counts are per context window, so they start over. What
the session still owes (the concept review, the searches that got no answer) is kept.
"""

import argparse
import json
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any, TextIO, cast

from pydantic import Field, ValidationError

from anamnema import compaction_rebuild, recall_hook
from anamnema.hook_merge import HookBinding
from anamnema.hook_session import new_window, state_path
from anamnema.loop_start import start_loop_check
from anamnema.recall_hook import RecallDeployment, recall_deployment
from anamnema.setup_config import Nonempty, SetupError, StrictModel


class WindowHookPolicy(StrictModel):
    """Claude Code's SessionStart event, its compaction source and the hook's bounds."""

    native_event: Nonempty
    compact_source: Nonempty
    max_input_bytes: int = Field(gt=0)
    hook_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)


def window_hook_policy(path: Path | None = None) -> WindowHookPolicy:
    try:
        text = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/window_hook.json").read_text(encoding="utf-8")
        )
        return WindowHookPolicy.model_validate_json(text)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid window hook policy ({type(exc).__name__})") from exc


def window_binding(executable: Path, deployment: Path, policy: WindowHookPolicy) -> HookBinding:
    """The one SessionStart group, for compactions only, the installer owns for hook state."""
    if not executable.is_absolute() or not deployment.is_absolute():
        raise SetupError("window hook paths must be absolute")
    return HookBinding(
        event=policy.native_event,
        command=(str(executable), "window-hook", "--deployment", str(deployment)),
        timeout_seconds=policy.hook_timeout_seconds,
        matcher=policy.compact_source,
    )


def run_window(
    stream: TextIO,
    deployment: RecallDeployment,
    policy: WindowHookPolicy,
    deployment_file: Path | None = None,
) -> dict[str, Any]:
    """Start the session's new window after a compaction; any other start changes nothing."""
    raw = stream.read(policy.max_input_bytes + 1)
    try:
        if len(raw.encode("utf-8")) > policy.max_input_bytes:
            raise SetupError("Claude hook input exceeds configured bound")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or deployment.state_dir is None:
            return {}
        data = cast(dict[str, Any], payload)
        if data.get("source") != policy.compact_source or not recall_hook.in_project(
            data.get("cwd"), deployment
        ):
            return {}
        path = state_path(deployment.state_dir, data.get("session_id"))
        if path is not None:
            new_window(path)
        transcript = Path(str(data.get("transcript_path") or ""))
        if path is not None and deployment.nightly_config is not None and transcript.is_file():
            # The compaction took the briefings out of the context: rebuild them, detached.
            session = str(data.get("session_id"))
            compaction_rebuild.start(deployment.nightly_config, session, transcript)
        if path is not None and deployment_file is not None and transcript.is_file():
            # The window this compaction closed gets its loop check, detached (the source project).
            start_loop_check(deployment, deployment_file, str(data.get("session_id")), transcript)
    except (SetupError, OSError, json.JSONDecodeError) as exc:
        print(f"window ERROR: {exc}", file=sys.stderr)
        return {"systemMessage": f"Memory hook state not reset after the compaction: {exc}"}
    return {}


def add_window_hook(parser: argparse.ArgumentParser) -> None:
    """``anamnema window-hook --deployment FILE [--window-policy FILE]``."""
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--window-policy", type=Path)


def run_window_hook(args: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Never raises and never blocks: a bad deployment is a visible notice."""
    try:
        policy = window_hook_policy(args.window_policy)
        deployment = recall_deployment(args.deployment)
    except SetupError as exc:
        return {"systemMessage": f"Memory hook state not reset after the compaction: {exc}"}
    return run_window(stream, deployment, policy, args.deployment)
