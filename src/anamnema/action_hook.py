"""PreToolUse: bring the lessons that fit an action into the session before it runs.

Harmless reads are skipped. For any other tool the hook asks the running memory service
for every admitted lesson that fits the action, with no fixed count: a cap of two had kept
fitting lessons away (lesson-delivery fix, 2026-11-27). The hook byte budget bounds the
context. Like recall, it uses one local HTTP call and the same deployment file; an outage,
a refusal or an empty answer adds no context and never blocks the action.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal, TextIO, cast

from pydantic import Field

from anamnema import delivery_receipt, recall_hook
from anamnema.action_targets import only_reads, target_of
from anamnema.concepts import load_vocabulary
from anamnema.delivery_log import ACTION_CHANNEL, record_delivery
from anamnema.gate_check import GateCheckSettings, foreground_gate
from anamnema.hook_merge import HookBinding
from anamnema.hook_session import (
    SessionState,
    load_session,
    record_action,
    rest_after_failure,
    resting,
    state_path,
)
from anamnema.mention_hook import answer_names, first_mentions
from anamnema.recall_hook import Fetch, RecallDeployment, recall_deployment
from anamnema.service_config import load_service
from anamnema.setup_config import Nonempty, SetupError, load_policy


class ActionHookPolicy(recall_hook.HookPolicy):
    native_event: Literal["PreToolUse"]
    native_fields: dict[Literal["event", "tool", "input", "cwd", "session"], Nonempty]
    # After the service failed the tool hooks rest, so an outage costs one wait.
    retry_seconds: float = Field(ge=0, allow_inf_nan=False)
    skip_tools: tuple[Nonempty, ...]
    action_fields: tuple[Nonempty, ...] = Field(min_length=1)
    max_action_characters: int = Field(gt=0)
    max_response_bytes: int = Field(gt=0)
    max_route_characters: int = Field(gt=0)
    max_context_bytes: int = Field(gt=0)
    header: Nonempty
    # What is sent of the tool input, for the concept road and the match rules (feature 4).
    input_fields: tuple[Nonempty, ...]
    # How many times per context window one concept brings lessons (326 lessons
    # once hung on one concept).
    action_concept_budget: int = Field(ge=0)
    # The cards the assistant's own actions may bring: at once, and in a context window
    # .
    mention_cards_per_message: int = Field(ge=0)
    mention_cards_per_window: int = Field(ge=0)
    # The input fields whose words can name an entity (description, command,
    # prompt).
    mention_fields: tuple[Nonempty, ...]
    rules_title: Nonempty
    # A Bash command that only reads brings nothing (noise search row 2).
    read_commands: tuple[Nonempty, ...]
    write_words: tuple[Nonempty, ...]
    foreground_gate: GateCheckSettings


def action_hook_policy(path: Path | None = None) -> ActionHookPolicy:
    return load_policy(
        ActionHookPolicy, "action_hook.json", path, "invalid action hook policy ({kind})"
    )


def action_binding(
    executable: Path, deployment: Path, policy: ActionHookPolicy, policy_file: Path | None = None
) -> HookBinding:
    """The one PreToolUse group the installer owns for lessons before an action."""
    if not executable.is_absolute() or not deployment.is_absolute():
        raise SetupError("action hook paths must be absolute")
    extra = ("--action-policy", str(policy_file)) if policy_file else ()
    return HookBinding(
        event=policy.native_event,
        command=(str(executable), "action-hook", "--deployment", str(deployment), *extra),
        timeout_seconds=policy.hook_timeout_seconds,
    )


def action_of(
    payload: object, deployment: RecallDeployment, policy: ActionHookPolicy
) -> str | None:
    """The action text to match lessons against, or None for a skipped tool, project or agent."""
    if not isinstance(payload, dict):
        raise SetupError("Claude hook input must be an object")
    data = cast(dict[str, Any], payload)
    fields = policy.native_fields
    if data.get(fields["event"]) != policy.native_event:
        raise SetupError("Claude hook event does not match the action handler")
    # A sub-agent starts fresh: it gets no lessons.
    if data.get("agent_id") or not recall_hook.in_session_folder(data.get(fields["cwd"])):
        return None
    tool = data.get(fields["tool"])
    if not isinstance(tool, str) or not tool:
        raise SetupError("PreToolUse requires a tool name")
    if tool in policy.skip_tools:
        return None
    arguments = data.get(fields["input"])
    values = cast(dict[str, Any], arguments) if isinstance(arguments, dict) else {}
    parts = [
        f"{name}: {values[name]}"
        for name in policy.action_fields
        if isinstance(values.get(name), str) and values[name].strip()
    ]
    return "\n".join([tool, *parts])[: policy.max_action_characters]


def _clip(text: object, limit: int) -> str:
    flat = " ".join(str(text).split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def render(result: dict[str, Any], policy: ActionHookPolicy) -> str:
    """The rule lessons first (they come every time), then every fitting lesson the byte
    budget holds, nearest first; empty when none fits."""
    return rendered(result, policy)[0]


def rendered(result: dict[str, Any], policy: ActionHookPolicy) -> tuple[str, list[str]]:
    """The context and the ids of the lessons it shows, for the delivery log.

    One byte budget for the whole context. The rule lessons come first, then the fitting ones,
    each while it fits; one that does not fit is left out and the later ones still come. When
    any was left out, a last line says how many and the last lessons taken give way for it;
    when not even that line fits, nothing comes. All that fits comes unchanged.
    """
    groups = (
        (policy.rules_title, cast(list[dict[str, Any]], result.get("always") or [])),
        (policy.header, cast(list[dict[str, Any]], result.get("lessons") or [])),
    )
    items = [
        (title, str(lesson.get("id")), _block(lesson, policy))
        for title, lessons in groups
        for lesson in lessons
    ]
    limit = policy.max_context_bytes
    taken: list[tuple[str, str, str]] = []
    for item in items:
        if len(_joined([*taken, item], 0).encode("utf-8")) <= limit:
            taken.append(item)
    omitted = len(items) - len(taken)
    while omitted and taken and len(_joined(taken, omitted).encode("utf-8")) > limit:
        taken.pop()
        omitted += 1
    text = _joined(taken, omitted)
    if len(text.encode("utf-8")) > limit:
        return "", []
    return text, [identity for _, identity, _ in taken]


def _joined(taken: list[tuple[str, str, str]], omitted: int) -> str:
    """The taken lessons under their titles, in order, and the notice when any was left out."""
    parts = [
        "\n".join([title, *(block for group, _, block in taken if group == title)])
        for title in dict.fromkeys(group for group, _, _ in taken)
    ]
    text = "\n\n".join(parts)
    if not omitted:
        return text
    notice = OMITTED.format(omitted)
    return f"{text}\n{notice}" if text else notice


def reach(lesson: dict[str, Any]) -> str:
    """Where a lesson's rule holds: a kind of thing or a project; a general rule says nothing."""
    where = str(lesson.get("applies_to") or "").strip()
    if where and lesson.get("scope") == "project":
        return f" (in project {where})"
    if where and lesson.get("scope") == "kind_of_thing":
        return f" (applies to {where})"
    return ""


# Said when lessons were left out at the byte bound.
OMITTED = "- {} more lessons did not fit the context limit and were left out."


def _block(lesson: dict[str, Any], policy: ActionHookPolicy) -> str:
    """One lesson as the hook shows it: its standing, statement, routes and exceptions."""
    statement = _clip(lesson.get("statement", ""), policy.max_route_characters)
    # A wrong rule stays a rule and is shown as wrong, with why; a rule names where it holds.
    wrong = str(lesson.get("wrong_reason") or "").strip()
    standing = (
        f"WRONG rule, kept as a warning: {wrong}"
        if wrong
        else (f"lesson, {lesson.get('severity', 'normal')}")
    )
    lines = [f"- [{standing}] {statement}{reach(lesson)} [{lesson.get('id')}]"]
    for route in cast(list[dict[str, Any]], lesson.get("routes") or []):
        mark = "EXCEPTION " if route.get("exception") is True else ""
        lines.append(
            f"  - {mark}if {_clip(route.get('condition', ''), policy.max_route_characters)}: "
            f"{_clip(route.get('correction', ''), policy.max_route_characters)}"
        )
    # The action names an entity whose card holds this rule's exception for it.
    for told in cast(list[dict[str, Any]], lesson.get("exceptions") or []):
        lines.append(
            f"  - EXCEPTION on the card of {told.get('entity')}: "
            f"{_clip(told.get('text', ''), policy.max_route_characters)} [{told.get('note')}]"
        )
    return "\n".join(lines)


def _rest_file(
    payload: object, deployment: RecallDeployment, policy: ActionHookPolicy
) -> Path | None:
    """The session's state file, where a failed call makes the tool hooks rest."""
    if deployment.state_dir is None or not isinstance(payload, dict):
        return None
    data = cast(dict[str, Any], payload)
    return state_path(deployment.state_dir, data.get(policy.native_fields["session"]))


def _tool_input(
    data: dict[str, Any], policy: ActionHookPolicy
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The tool's input as given, and only the fields the policy lets through."""
    raw_input = data.get(policy.native_fields["input"])
    given = cast(dict[str, Any], raw_input) if isinstance(raw_input, dict) else {}
    return given, {k: given[k] for k in policy.input_fields if k in given}


def _advice_body(
    action: str,
    deployment: RecallDeployment,
    call: tuple[str, dict[str, Any], str],
    session: SessionState,
    policy: ActionHookPolicy,
) -> dict[str, Any]:
    """What the advice service is asked: the action, the call, and what this session spent."""
    tool, tool_input, key = call
    return {
        "action": action,
        "cwd": str(deployment.cwd),
        "tool": tool,
        "tool_input": tool_input,
        "new_target": key not in session.components,
        "spent": sorted(c for c, n in session.advised.items() if n >= policy.action_concept_budget),
    }


def _advice_context(
    ask: Fetch,
    request: tuple[str, dict[str, Any], str],
    state: tuple[Path | None, SessionState, str],
    policy: ActionHookPolicy,
) -> str:
    """Ask the service for advice, record what was delivered, and return the context to show."""
    url, body, bearer = request
    rest, session, key = state
    result = ask(url, body, bearer, policy)
    context, shown = rendered(result, policy)
    if rest is not None:
        turn = (session.messages, session.windows)
        record_delivery(rest, ACTION_CHANNEL, turn, [], lessons=shown)
        record_action(
            rest,
            key if body["new_target"] else None,
            answer_names(result.get("advised")),
            answer_names(result.get("fired")),
        )
    return context


def run_action(
    stream: TextIO,
    deployment: RecallDeployment,
    policy: ActionHookPolicy,
    ask: Fetch = recall_hook.fetch,
) -> dict[str, Any]:
    """Native output: context, nothing, or a visible non-blocking notice on failure."""
    try:
        payload = recall_hook.read_hook_input(stream, policy.max_input_bytes)
        action = action_of(payload, deployment, policy)
        if action is None:
            return {}
        data = cast(dict[str, Any], payload)
        tool = str(data.get(policy.native_fields["tool"]) or "")
        given, tool_input = _tool_input(data, policy)
        command = str(tool_input.get("command") or "") or None
        rest = _rest_file(payload, deployment, policy)
        session = load_session(rest) if rest is not None else SessionState()
        before = delivery_receipt.mark(rest)
        still = rest is not None and resting(session)
        service = load_service(deployment.service_config)
        base = service.bind.url()
        bearer = recall_hook.service_bearer(deployment, service)
        # A name the action uses brings its card, a read's too.
        said = " ".join(str(given.get(k) or "") for k in policy.mention_fields).strip()
        mentions = (f"{base}{service.mentions_path}", bearer, ask, policy)
        cards = (
            first_mentions(said, rest, mentions, policy) if rest and not still and said else None
        )
        # A held briefing the action names by its words is announced, as a message's would be.
        embed = (f"{base}{service.embed_path}", bearer, ask, policy)
        session_id = str(data.get(policy.native_fields["session"]))
        carry = (
            recall_hook.carry_part(rest, deployment, session_id, embed, (said, set()), False, False)
            if rest and not still and said
            else recall_hook.Carried()
        )
        reached = carry.text
        cards = "\n\n".join(part for part in (reached, cards) if part) or None
        notice = reached if carry.failed else None

        def told(answer: dict[str, Any]) -> dict[str, Any]:
            """The answer with the run's receipt, and the carry-over's failure notice if any.
            The foreground-gate warning is a local rule, not memory: it is never counted. With
            the call's id the receipt waits for the hook after the call, which a client shows."""
            if notice:
                answer = {**answer, "systemMessage": notice}
            other = {"briefing title": carry.titles}
            line = delivery_receipt.receipt(delivery_receipt.since(rest, before, other))
            if delivery_receipt.hold(rest, str(data.get("tool_use_id") or ""), line):
                return answer
            return delivery_receipt.with_receipt(answer, line)

        if only_reads(command, policy.read_commands, policy.write_words):
            return told(_context(cards or "", policy))
        warning = _gate_warning(tool, tool_input, data, policy)
        if still:
            return told(_context(warning or "", policy))
        key = target_of(tool, tool_input, data.get(policy.native_fields["cwd"])).key()
        url = f"{base}{service.advice_path}"
        body = _advice_body(action, deployment, (tool, tool_input, key), session, policy)
        try:
            context = _advice_context(ask, (url, body, bearer), (rest, session, key), policy)
            context = "\n\n".join(part for part in (warning, context, cards) if part)
        except SetupError as exc:
            return told(_advice_failed(exc, rest, (warning, cards), policy))
    except (SetupError, json.JSONDecodeError) as exc:
        print(f"action ERROR: {exc}", file=sys.stderr)
        return {"systemMessage": f"Lessons before this action skipped: {exc}"}
    print("action SUCCESS", file=sys.stderr)
    return told(_context(context, policy))


def _advice_failed(
    exc: SetupError,
    rest: Path | None,
    shown_parts: tuple[str | None, str | None],
    policy: ActionHookPolicy,
) -> dict[str, Any]:
    """The answer when the lessons could not be fetched: the warning and the cards, with a notice.

    The cards already count as brought: they come with the notice, never lost.
    """
    if rest is not None:
        rest_after_failure(rest, policy.retry_seconds)
    print(f"action ERROR: {exc}", file=sys.stderr)
    shown = "\n\n".join(part for part in shown_parts if part)
    return {
        **_context(shown, policy),
        "systemMessage": f"Lessons before this action skipped: {exc}",
    }


def _context(context: str, policy: ActionHookPolicy) -> dict[str, Any]:
    if not context:
        return {}
    return {
        "hookSpecificOutput": {"hookEventName": policy.native_event, "additionalContext": context}
    }


def _gate_warning(
    tool: str, tool_input: dict[str, Any], data: dict[str, Any], policy: ActionHookPolicy
) -> str | None:
    """The foreground-gate warning, read here from the call itself: it never needs the
    service, so it comes during an outage too."""
    if tool != "Bash":
        return None
    target = target_of(tool, tool_input, data.get(policy.native_fields["cwd"]))
    return foreground_gate(target, load_vocabulary(), policy.foreground_gate)


def add_action_hook(parser: argparse.ArgumentParser) -> None:
    """``anamnema action-hook --deployment FILE [--action-policy FILE]``, native JSON on stdin."""
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--action-policy", type=Path)


def run_action_hook(args: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Never raises and never blocks: a bad deployment is a visible notice, like an outage."""
    try:
        policy = action_hook_policy(args.action_policy)
        deployment = recall_deployment(args.deployment)
    except SetupError as exc:
        return {"systemMessage": f"Lessons before this action skipped: {exc}"}
    return run_action(stream, deployment, policy)
