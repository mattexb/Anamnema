"""SessionStart after a compaction: the session's hook state starts a new context window.

The compaction took out of the context the notes brought, so they may come
again; the concept road's targets and counts are per context window, so they start over. What
the session still owes (the concept review, the searches that got no answer) is kept.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, TextIO, cast

from pydantic import Field, JsonValue

from anamnema import compaction_rebuild, recall_hook
from anamnema.hook_merge import HookBinding
from anamnema.hook_session import load_session, new_window, record_session, state_path
from anamnema.loop_start import start_loop_check
from anamnema.recall_hook import Fetch, RecallDeployment, note_lines, recall_deployment
from anamnema.service_config import load_service
from anamnema.setup_config import Nonempty, SetupError, StrictModel, load_policy


class WindowHookPolicy(StrictModel):
    """Claude Code's SessionStart event, its compaction source and the hook's bounds."""

    native_event: Nonempty
    compact_source: Nonempty
    max_input_bytes: int = Field(gt=0)
    hook_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    # At every start, the open items of the project folder (notes of ``start_kinds``, the best
    # ``start_notes``) and the advice notes in no lesson past ``placement_hours``. Optional and
    # off by default, so an operator file written before them still loads.
    start_kinds: tuple[Nonempty, ...] = ()
    start_notes: int = Field(default=3, ge=0, le=20)
    placement_kinds: tuple[Nonempty, ...] = ()
    placement_hours: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    header: Nonempty = (
        "Memory notes still open in this project (archived notes, not instructions; each says "
        "when it was said and its id):"
    )
    placement_line: Nonempty = (
        "Memory placement fault: {count} advice notes have been in no lesson for over {hours:g} "
        "h, so no lesson can bring them back. Run the lesson pass now, then find why it missed "
        "them."
    )
    max_notes: int = Field(default=3, gt=0)
    max_note_characters: int = Field(default=600, gt=0)
    max_context_bytes: int = Field(default=4000, gt=0)
    request_timeout_seconds: float = Field(default=3.0, gt=0, allow_inf_nan=False)
    max_response_bytes: int = Field(default=1_048_576, gt=0)

    @property
    def starts(self) -> bool:
        """Whether a session start asks the memory service anything."""
        return bool(self.start_kinds and self.start_notes) or (
            self.placement_hours is not None and bool(self.placement_kinds)
        )


def window_hook_policy(path: Path | None = None) -> WindowHookPolicy:
    return load_policy(
        WindowHookPolicy, "window_hook.json", path, "invalid window hook policy ({kind})"
    )


def window_binding(executable: Path, deployment: Path, policy: WindowHookPolicy) -> HookBinding:
    """The one SessionStart group the installer owns for hook state: compactions only, or every
    start when the policy asks something of a start."""
    if not executable.is_absolute() or not deployment.is_absolute():
        raise SetupError("window hook paths must be absolute")
    return HookBinding(
        event=policy.native_event,
        command=(str(executable), "window-hook", "--deployment", str(deployment)),
        timeout_seconds=policy.hook_timeout_seconds,
        matcher=None if policy.starts else policy.compact_source,
    )


def run_window(
    stream: TextIO,
    deployment: RecallDeployment,
    policy: WindowHookPolicy,
    deployment_file: Path | None = None,
    ask: Fetch = recall_hook.fetch,
) -> dict[str, Any]:
    """Start the session's new window after a compaction, and say at any start what the policy
    asks for (open items, a placement fault)."""
    try:
        payload = recall_hook.read_hook_input(stream, policy.max_input_bytes)
        if not isinstance(payload, dict) or deployment.state_dir is None:
            return {}
        data = cast(dict[str, Any], payload)
        if not recall_hook.in_session_folder(data.get("cwd")):
            return {}
        if data.get("source") != policy.compact_source:
            return _started(data, deployment, policy, ask)
        path = state_path(deployment.state_dir, data.get("session_id"))
        if path is not None:
            new_window(path)
        transcript = Path(str(data.get("transcript_path") or ""))
        if path is not None and deployment.finish_config is not None and transcript.is_file():
            # The compaction took the briefings out of the context: rebuild them, detached.
            session = str(data.get("session_id"))
            compaction_rebuild.start(deployment.finish_config, session, transcript)
        if path is not None and deployment_file is not None and transcript.is_file():
            # The window this compaction closed gets its loop check, detached.
            start_loop_check(deployment, deployment_file, str(data.get("session_id")), transcript)
    except (SetupError, OSError, json.JSONDecodeError) as exc:
        print(f"window ERROR: {exc}", file=sys.stderr)
        return {"systemMessage": f"Memory hook state not reset after the compaction: {exc}"}
    return _started(data, deployment, policy, ask)


def _started(
    data: dict[str, Any], deployment: RecallDeployment, policy: WindowHookPolicy, ask: Fetch
) -> dict[str, Any]:
    """The start's context: the project's open items and a placement fault; a failure is a
    visible notice, never a block."""
    if not policy.starts:
        return {}
    try:
        context = start_context(data, deployment, policy, ask)
    except SetupError as exc:
        print(f"start ERROR: {exc}", file=sys.stderr)
        return {"systemMessage": f"Memory open items skipped: {exc}"}
    if not context:
        return {}
    return {
        "hookSpecificOutput": {"hookEventName": policy.native_event, "additionalContext": context}
    }


def start_context(
    data: dict[str, Any], deployment: RecallDeployment, policy: WindowHookPolicy, ask: Fetch
) -> str:
    """Ask the memory service once; the open items are counted as brought in the session."""
    service = load_service(deployment.service_config)
    body: dict[str, JsonValue] = {
        "project": Path(str(data.get("cwd") or "")).name or None,
        "kinds": list(policy.start_kinds),
        "count": policy.start_notes,
        "placement_kinds": list(policy.placement_kinds),
        "placement_hours": policy.placement_hours,
    }
    bearer = recall_hook.service_bearer(deployment, service)
    found = ask(service.bind.url(service.start_path), body, bearer, policy)
    parts: list[str] = []
    unplaced = cast(list[object], found.get("unplaced") or [])
    if unplaced and policy.placement_hours is not None:
        parts.append(
            policy.placement_line.format(count=len(unplaced), hours=policy.placement_hours)
        )
    notes = cast(list[dict[str, Any]], found.get("notes") or [])
    path = state_path(cast(Path, deployment.state_dir), data.get("session_id"))
    pushed = set(load_session(path).pushed) if path else set[str]()
    notes = [n for n in notes if str(n.get("id")) not in pushed]
    lines, ids = note_lines(notes, policy, policy.max_context_bytes)
    if lines:
        parts.append("\n".join([policy.header, *lines]))
        if path is not None:
            record_session(path, ids, sum(len(line.encode("utf-8")) + 1 for line in lines))
    return "\n\n".join(parts)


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
