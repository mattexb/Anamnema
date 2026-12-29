"""PostToolUse and PostToolUseFailure: notes for the subject a tool's failure opens.

Tool output is untrusted: only lines naming a failure are read, they only choose the search, and
none of their text reaches the context. After a failed call its error and output are read; after a
call that succeeded only a command's separate stderr is read, and the notes are worded as a possible
issue, since stderr may hold a warning. The notes share the session state of the prompt hook
(``hook_session``): never one already brought in the session, the same budget, and the same failure
again (its vector at least ``same_topic_similarity`` close to the last one) brings nothing. Without
the deployment's ``state_dir`` the hook adds nothing."""

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, TextIO, cast

from pydantic import Field, JsonValue

from anamnema import action_hook, delivery_receipt, recall_hook
from anamnema.delivery_log import RESULT_CHANNEL, record_delivery
from anamnema.hook_merge import HookBinding
from anamnema.hook_session import (
    SessionState,
    cosine,
    load_session,
    record_action,
    record_session,
    rest_after_failure,
    resting,
    state_path,
)
from anamnema.mention_hook import answer_names
from anamnema.recall_hook import Fetch, RecallDeployment, note_lines, recall_deployment
from anamnema.service_config import load_service
from anamnema.setup_config import Nonempty, SetupError, load_policy

FAILURE_EVENT = "PostToolUseFailure"
SUCCESS_EVENT = "PostToolUse"


class ResultHookPolicy(recall_hook.HookPolicy):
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
    max_response_bytes: int = Field(gt=0)
    max_notes: int = Field(gt=0)
    max_note_characters: int = Field(gt=0)
    max_context_bytes: int = Field(gt=0)
    header: Nonempty
    failure_title: Nonempty
    warning_title: Nonempty
    # Before the notes, the lessons of the activities the failure names that this context window
    # has not met (the advice service's failure road); they take the notes' places first. The
    # same failure again still brings them, only its notes are passed over. Optional, so an
    # operator file written before it still loads.
    failure_advice: bool = False


# Asks the advice service for a failure's lessons, given the activities already met.
Advise = Callable[[str, tuple[str, ...]], dict[str, Any]]


def result_hook_policy(path: Path | None = None) -> ResultHookPolicy:
    return load_policy(
        ResultHookPolicy, "result_hook.json", path, "invalid result hook policy ({kind})"
    )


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
        # Each part on its own line, never the error joined to the output's first line.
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
    # A sub-agent starts fresh: it gets no notes and no lessons.
    if data.get("agent_id") or data.get(fields["tool"]) not in policy.action_tools:
        return None
    path = state_path(deployment.state_dir, data.get(fields["session"]))
    lines = result_lines(data, policy)
    if path is None or not lines:
        return None
    return " ".join(lines)[: policy.max_question_characters], path, event == FAILURE_EVENT


def result_context(
    failure: str,
    path: Path,
    failed: bool,
    search: recall_hook.Search,
    policy: ResultHookPolicy,
    advise: Advise | None = None,
) -> str:
    """The lessons of the activities a new failure names, then notes for it, never one already
    brought in the session, within the session's budget."""
    state = load_session(path)
    if resting(state):
        return ""
    try:
        lessons, shown = _failure_lessons(failure, path, state, advise)
        room = policy.max_notes - len(shown)
        found: dict[str, Any] = search.notes(failure, policy) if room > 0 else {}
        vector = recall_hook.vector_of(found) if found else ()
    except SetupError:
        rest_after_failure(path, policy.retry_seconds)
        raise
    repeated = bool(state.result_vector) and bool(vector)
    if repeated and cosine(vector, state.result_vector) < policy.same_topic_similarity:
        repeated = False
    notes = [
        n
        for n in cast(list[dict[str, Any]], found.get("notes") or [])
        if n.get("id") not in state.pushed and not repeated
    ][: max(room, 0)]
    lines, ids = note_lines(
        notes,
        policy,
        policy.session_characters - state.injected - len(lessons.encode("utf-8")),
        recall_hook.suspected_notes(path),
    )
    spent = sum(len(line.encode("utf-8")) + 1 for line in lines) + len(lessons.encode("utf-8"))
    fields: dict[str, object] = {"result_vector": vector} if vector and not repeated else {}
    record_session(path, [*shown, *ids], spent, **fields)
    held = [str(n.get("id")) for n in notes if str(n.get("id")) not in ids]
    turn = (state.messages, state.windows)
    record_delivery(path, RESULT_CHANNEL, turn, ids, omitted_for_budget=held, lessons=shown)
    parts = [lessons] if lessons else []
    if lines:
        parts.append("\n".join([policy.header, *lines]))
    if not parts:
        return ""
    title = policy.failure_title if failed else policy.warning_title
    return "\n".join([title, *parts])


def _failure_lessons(
    failure: str, path: Path, state: SessionState, advise: Advise | None
) -> tuple[str, list[str]]:
    """The rendered lessons of the activities the failure names, and their ids; the activities
    are counted as met whether or not lessons came."""
    if advise is None:
        return "", []
    met = tuple(sorted({*state.advised, *state.named}))
    result = advise(failure, met)
    lessons = [
        item
        for item in cast(list[dict[str, Any]], result.get("lessons") or [])
        if item.get("id") not in state.pushed
    ]
    text, shown = action_hook.rendered({"lessons": lessons}, action_hook.action_hook_policy())
    record_action(
        path, None, answer_names(result.get("advised")), [], answer_names(result.get("named"))
    )
    return text, shown


def run_result(
    stream: TextIO,
    deployment: RecallDeployment,
    policy: ResultHookPolicy,
    ask: Fetch = recall_hook.fetch,
) -> dict[str, Any]:
    """Native output: context, nothing, or a visible non-blocking notice on failure; first the
    receipt the hook before this call held for it."""
    held: str | None = None
    try:
        payload = recall_hook.read_hook_input(stream, policy.max_input_bytes)
        held = _held_receipt(payload, deployment, policy)
        found = failure_of(payload, deployment, policy)
        if found is None:
            return _first(held, {})
        failure, path, failed = found
        before = delivery_receipt.mark(path)
        service = load_service(deployment.service_config)
        url = service.bind.url(service.search_path)
        bearer = recall_hook.service_bearer(deployment, service)
        search = recall_hook.Search(url, bearer, ask, 0.0)
        advise = (
            _advisor(
                f"{service.bind.url()}{service.advice_path}", bearer, ask, (deployment, policy)
            )
            if policy.failure_advice
            else None
        )
        context = result_context(failure, path, failed, search, policy, advise)
        event = str(cast(dict[str, Any], payload)[policy.native_fields["event"]])
    except (SetupError, json.JSONDecodeError) as exc:
        print(f"result ERROR: {exc}", file=sys.stderr)
        return _first(held, {"systemMessage": f"Memory notes after this tool skipped: {exc}"})
    print("result SUCCESS", file=sys.stderr)
    if not context:
        return _first(held, {})
    answer: dict[str, Any] = {
        "hookSpecificOutput": {"hookEventName": event, "additionalContext": context}
    }
    found_now = delivery_receipt.since(path, before)
    return _first(held, delivery_receipt.with_receipt(answer, delivery_receipt.receipt(found_now)))


def _held_receipt(
    payload: object, deployment: RecallDeployment, policy: ResultHookPolicy
) -> str | None:
    """The receipt the hook before this tool call held for it, taken; None without one."""
    if not isinstance(payload, dict) or not deployment.state_dir:
        return None
    data = cast(dict[str, Any], payload)
    if not recall_hook.in_session_folder(data.get(policy.native_fields["cwd"])):
        return None
    path = state_path(deployment.state_dir, data.get(policy.native_fields["session"]))
    return delivery_receipt.release(path, str(data.get("tool_use_id") or ""))


def _first(held: str | None, answer: dict[str, Any]) -> dict[str, Any]:
    """``answer`` with the held receipt as the first line of its visible message."""
    if held is None:
        return answer
    told = answer.get("systemMessage")
    return {**answer, "systemMessage": f"{held}\n{told}" if told else held}


def _advisor(
    url: str, bearer: str, ask: Fetch, bound: tuple[RecallDeployment, ResultHookPolicy]
) -> Advise:
    """The advice service's failure road, for this deployment."""
    deployment, policy = bound

    def advise(failure: str, met: tuple[str, ...]) -> dict[str, Any]:
        body: dict[str, JsonValue] = {
            "action": failure,
            "cwd": str(deployment.cwd),
            "failure": True,
            "spent": list(met),
        }
        return ask(url, body, bearer, policy)

    return advise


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
