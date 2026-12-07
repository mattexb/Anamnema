"""PostToolUse and PostToolUseFailure: notes for the subject a tool's failure opens.

Ported from the source project (``hooks.py`` ``post_tool``, ``failure_lines``, ``success_lines``,
``marker_lines``; 7b8d1c9): before it, Anamnema brought nothing after a failing command. Tool
output is untrusted: only lines naming a failure are read, they only choose the search, and none
of their text reaches the context. After a failed call its error and output are read; after a
call that succeeded only a command's separate stderr is read, and the notes are worded as a
possible issue, since stderr may hold a warning. The notes share the session state of the prompt
hook (``hook_session``): never one already brought in the session, the same budget, and the same
failure again (its vector at least ``same_topic_similarity`` close to the last one) brings
nothing. Without the deployment's ``state_dir`` the hook adds nothing.
"""

import argparse
import json
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, Self, TextIO, cast

from pydantic import Field, ValidationError, model_validator

from anamnema import recall_hook
from anamnema.delivery_log import RESULT_CHANNEL, record_delivery
from anamnema.hook_merge import HookBinding
from anamnema.hook_session import (
    cosine,
    load_session,
    record_session,
    rest_after_failure,
    resting,
    state_path,
)
from anamnema.recall_hook import Fetch, RecallDeployment, note_lines, recall_deployment
from anamnema.service_config import load_service
from anamnema.setup_config import Nonempty, SetupError, StrictModel

FAILURE_EVENT = "PostToolUseFailure"
SUCCESS_EVENT = "PostToolUse"


class ResultHookPolicy(StrictModel):
    native_events: tuple[Literal["PostToolUse", "PostToolUseFailure"], ...] = Field(min_length=1)
    native_fields: dict[Literal["event", "tool", "response", "error", "cwd", "session"], Nonempty]
    action_tools: tuple[Nonempty, ...] = Field(min_length=1)
    output_tools: tuple[Nonempty, ...]
    response_keys: tuple[Nonempty, ...] = Field(min_length=1)
    stderr_key: Nonempty
    markers: tuple[Nonempty, ...] = Field(min_length=1)
    result_characters: int = Field(gt=0)
    max_question_characters: int = Field(gt=0)
    same_topic_similarity: float = Field(gt=0, le=1)
    session_characters: int = Field(gt=0)
    push_similarity: float = Field(gt=0, le=1)
    retry_seconds: float = Field(ge=0, allow_inf_nan=False)
    max_input_bytes: int = Field(gt=0)
    request_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    hook_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    max_response_bytes: int = Field(gt=0)
    max_notes: int = Field(gt=0)
    max_note_characters: int = Field(gt=0)
    max_context_bytes: int = Field(gt=0)
    header: Nonempty
    failure_title: Nonempty
    warning_title: Nonempty

    @model_validator(mode="after")
    def request_inside_hook(self) -> Self:
        if self.request_timeout_seconds >= self.hook_timeout_seconds:
            raise ValueError("the service request must end before the hook timeout")
        return self


def result_hook_policy(path: Path | None = None) -> ResultHookPolicy:
    try:
        text = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/result_hook.json").read_text(encoding="utf-8")
        )
        return ResultHookPolicy.model_validate_json(text)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid result hook policy ({type(exc).__name__})") from exc


def result_bindings(
    executable: Path, deployment: Path, policy: ResultHookPolicy, policy_file: Path | None = None
) -> tuple[HookBinding, ...]:
    """One group per tool-result event the installer owns."""
    if not executable.is_absolute() or not deployment.is_absolute():
        raise SetupError("result hook paths must be absolute")
    extra = ("--result-policy", str(policy_file)) if policy_file else ()
    command = (str(executable), "result-hook", "--deployment", str(deployment), *extra)
    return tuple(
        HookBinding(event=event, command=command, timeout_seconds=policy.hook_timeout_seconds)
        for event in policy.native_events
    )


def marker_lines(text: str, characters: int, markers: tuple[str, ...]) -> list[str]:
    """The lines naming a failure marker, from the text's last ``characters``."""
    text = text[-characters:]
    return [line.strip() for line in text.splitlines() if any(m in line.lower() for m in markers)]


def result_lines(data: dict[str, Any], policy: ResultHookPolicy) -> list[str]:
    """After a failure its error and output; after a success only a command's separate stderr."""
    fields = policy.native_fields
    response = data.get(fields["response"])
    if data.get(fields["event"]) == SUCCESS_EVENT:
        if data.get(fields["tool"]) not in policy.output_tools or not isinstance(response, dict):
            return []
        stderr = cast(dict[str, Any], response).get(policy.stderr_key)
        if not isinstance(stderr, str):
            return []
        return marker_lines(stderr, policy.result_characters, policy.markers)
    text = str(data.get(fields["error"]) or "")
    if isinstance(response, str):
        text += "\n" + response
    elif isinstance(response, dict):
        values = cast(dict[str, Any], response)
        # Each part on its own line: the source project 7b8d1c9 joined the error to the output's first line.
        text += "".join(
            "\n" + str(values[key])
            for key in policy.response_keys
            if isinstance(values.get(key), str)
        )
    return marker_lines(text, policy.result_characters, policy.markers)


def failure_of(
    payload: object, deployment: RecallDeployment, policy: ResultHookPolicy
) -> tuple[str, Path, bool] | None:
    """The failure to search for, the session's state file and whether the call failed."""
    if not isinstance(payload, dict):
        raise SetupError("Claude hook input must be an object")
    data = cast(dict[str, Any], payload)
    fields = policy.native_fields
    event = data.get(fields["event"])
    if event not in policy.native_events:
        raise SetupError("Claude hook event does not match the result handler")
    if not recall_hook.in_session_folder(data.get(fields["cwd"])) or not deployment.state_dir:
        return None
    if data.get(fields["tool"]) not in policy.action_tools:
        return None
    path = state_path(deployment.state_dir, data.get(fields["session"]))
    lines = result_lines(data, policy)
    if path is None or not lines:
        return None
    return " ".join(lines)[: policy.max_question_characters], path, event == FAILURE_EVENT


def result_context(
    failure: str, path: Path, failed: bool, search: recall_hook.Search, policy: ResultHookPolicy
) -> str:
    """The notes for a new failure, never one already brought, within the session's budget."""
    state = load_session(path)
    if resting(state):
        return ""
    try:
        found = search.notes(failure, policy)
        vector = recall_hook.vector_of(found)
    except SetupError:
        rest_after_failure(path, policy.retry_seconds)
        raise
    if state.result_vector and cosine(vector, state.result_vector) >= policy.same_topic_similarity:
        return ""
    notes = [
        n
        for n in cast(list[dict[str, Any]], found.get("notes") or [])
        if n.get("id") not in state.pushed
    ]
    lines, ids = note_lines(
        notes,
        policy,
        policy.session_characters - state.injected,
        recall_hook.suspected_notes(path),
    )
    spent = sum(len(line.encode("utf-8")) + 1 for line in lines)
    record_session(path, ids, spent, result_vector=vector)
    held = [str(n.get("id")) for n in notes[: policy.max_notes] if str(n.get("id")) not in ids]
    turn = (state.messages, state.windows)
    record_delivery(path, RESULT_CHANNEL, turn, ids, omitted_for_budget=held)
    if not lines:
        return ""
    title = policy.failure_title if failed else policy.warning_title
    return "\n".join([title, policy.header, *lines])


def run_result(
    stream: TextIO,
    deployment: RecallDeployment,
    policy: ResultHookPolicy,
    ask: Fetch = recall_hook.fetch,
) -> dict[str, Any]:
    """Native output: context, nothing, or a visible non-blocking notice on failure."""
    raw = stream.read(policy.max_input_bytes + 1)
    try:
        if len(raw.encode("utf-8")) > policy.max_input_bytes:
            raise SetupError("Claude hook input exceeds configured bound")
        payload = json.loads(raw)
        found = failure_of(payload, deployment, policy)
        if found is None:
            return {}
        failure, path, failed = found
        service = load_service(deployment.service_config)
        url = service.bind.url(service.search_path)
        bearer = recall_hook.service_bearer(deployment, service)
        search = recall_hook.Search(url, bearer, ask, 0.0)
        context = result_context(failure, path, failed, search, policy)
        event = str(cast(dict[str, Any], payload)[policy.native_fields["event"]])
    except (SetupError, json.JSONDecodeError) as exc:
        print(f"result ERROR: {exc}", file=sys.stderr)
        return {"systemMessage": f"Memory notes after this tool skipped: {exc}"}
    print("result SUCCESS", file=sys.stderr)
    if not context:
        return {}
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": context}}


def add_result_hook(parser: argparse.ArgumentParser) -> None:
    """``anamnema result-hook --deployment FILE [--result-policy FILE]``, native JSON on stdin."""
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--result-policy", type=Path)


def run_result_hook(args: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Never raises and never blocks: a bad deployment is a visible notice, like an outage."""
    try:
        policy = result_hook_policy(args.result_policy)
        deployment = recall_deployment(args.deployment)
    except SetupError as exc:
        return {"systemMessage": f"Memory notes after this tool skipped: {exc}"}
    return run_result(stream, deployment, policy)
