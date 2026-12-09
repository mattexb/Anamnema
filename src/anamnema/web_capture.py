"""A web search saved whole, to wait for extraction (web memory, part 1).

Claude Code's PostToolUse hook hands every ``WebSearch`` and ``WebFetch`` call to ``anamnema
web-capture``, its own hook, bound to those two tools only. One call is one capture: its id is the
hash of the session, the tool-use id and the tool input, so the same call delivered twice (the hook,
then a rescue) is one capture, and a genuine repeat search is another. The capture is masked
(``speech.scrub_prose``, a password-shape heuristic, not a secret scanner), written owner-only to a
temporary name and renamed into place, under the install's own state folder. A write that fails
leaves a marker and the call goes on: the transcript still holds the result, and ``anamnema
web-rescue`` saves it again from the session's transcript or its subagents'."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO, cast

from pydantic import Field

from anamnema import settings_files
from anamnema.hook_merge import HookBinding
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.speech import scrub_prose
from anamnema.speech_policy import SpeechPolicy, speech_policy

CAPTURE_SUFFIX = ".json"
TEMPORARY_SUFFIX = ".part"


class WebCapturePolicy(StrictModel):
    """Which tools are saved, how a capture is written, and the hook's bounds."""

    tools: tuple[Nonempty, ...] = Field(min_length=1)
    pending_folder: Nonempty
    input_fields: tuple[Nonempty, ...] = Field(min_length=1)
    failed_folder: Nonempty
    subagent_folder: Nonempty
    file_mode: int = Field(ge=0, le=0o777)
    max_result_bytes: int = Field(gt=0)
    max_input_bytes: int = Field(gt=0)
    hook_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    tool_marks: tuple[Nonempty, ...] = Field(min_length=1)


def web_capture_binding(
    executable: Path, state_root: Path, policy: WebCapturePolicy, chain: tuple[str, ...] = ()
) -> HookBinding:
    """The PostToolUse group bound to the web tools only, saving under the install's state.

    ``chain`` holds the arguments a save passes on to the detached extraction and store run.

    Raises:
        SetupError: When a path is not absolute.
    """
    if not executable.is_absolute() or not state_root.is_absolute():
        raise SetupError("web capture hook paths must be absolute")
    folder = state_root / policy.pending_folder
    return HookBinding(
        event="PostToolUse",
        command=(str(executable), "web-capture", "--web-dir", str(folder), *chain),
        timeout_seconds=policy.hook_timeout_seconds,
        matcher="|".join(policy.tools),
    )


def web_kick_binding(
    executable: Path, state_root: Path, policy: WebCapturePolicy, chain: tuple[str, ...]
) -> HookBinding:
    """The SessionEnd group that starts a run for searches a stopped run left waiting.

    Raises:
        SetupError: When a path is not absolute.
    """
    if not executable.is_absolute() or not state_root.is_absolute():
        raise SetupError("web capture hook paths must be absolute")
    folder = state_root / policy.pending_folder
    return HookBinding(
        event="SessionEnd",
        command=(str(executable), "web-kick", "--web-dir", str(folder), *chain),
        timeout_seconds=policy.hook_timeout_seconds,
    )


def web_capture_policy(path: Path | None = None) -> WebCapturePolicy:
    """The packaged capture policy, or the one at ``path``.

    Raises:
        SetupError: When it cannot be read or does not validate.
    """
    try:
        text = path.read_text(encoding="utf-8") if path else settings_files.text("web.json")
        section = json.dumps(json.loads(text)["capture"])
        return WebCapturePolicy.model_validate_json(section)
    except (OSError, ValueError, KeyError) as exc:
        raise SetupError(f"invalid web capture policy ({type(exc).__name__})") from exc


@dataclass(frozen=True)
class WebCall:
    """One web tool call and its result, as the hook or a transcript gives it."""

    session: str
    tool: str
    tool_use_id: str
    tool_input: dict[str, str]
    result: str
    agent: str = ""
    at: str = ""
    code: int = 0

    def capture_id(self) -> str:
        """The stable id of this call: session, tool-use id and input."""
        key = json.dumps([self.session, self.tool_use_id, self.tool_input], sort_keys=True)
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _object(value: object) -> dict[str, Any]:
    """A JSON object from untrusted input, or an empty one."""
    return cast(dict[str, Any], value) if isinstance(value, dict) else {}


def _items(value: object) -> list[Any]:
    """A JSON array from untrusted input, or an empty one."""
    return cast(list[Any], value) if isinstance(value, list) else []


def _fields(given: object, policy: WebCapturePolicy) -> dict[str, str]:
    """The kept input fields of a tool call, as text."""
    found = _object(given)
    return {key: str(found[key]) for key in policy.input_fields if key in found}


def search_text(response: dict[str, Any]) -> str:
    """A WebSearch hook response written as the transcript writes it.

    The hook gets ``{"query", "results": [{"tool_use_id", "content": [links]}, "<answer>"]}``;
    the transcript holds ``Web search results for query: "<query>"``, the links, then the answer.
    """
    links: list[Any] = []
    answers: list[str] = []
    for part in _items(response.get("results")):
        content: object = _object(part).get("content")
        if isinstance(content, list):
            links += cast(list[Any], content)
        else:
            answers.append(result_text(part))
    head = f'Web search results for query: "{response.get("query", "")}"'
    body = f"Links: {json.dumps(links, ensure_ascii=False)}"
    return "\n\n".join([head, body, *answers])


def result_text(response: object) -> str:
    """The text of a tool response, whatever shape the tool gives it."""
    if isinstance(response, str):
        return response
    if isinstance(response, list):
        return "\n".join(result_text(part) for part in cast(list[Any], response))
    if isinstance(response, dict):
        found = cast(dict[str, Any], response)
        if "query" in found and "results" in found:
            return search_text(found)
        for key in ("result", "text", "content", "results"):
            if key in found:
                return result_text(found[key])
        return json.dumps(found, ensure_ascii=False)
    return "" if response is None else str(response)


def call_from_payload(payload: dict[str, Any], policy: WebCapturePolicy) -> WebCall:
    """The web call a PostToolUse payload carries."""
    response: object = payload.get("tool_response")
    code: object = _object(response).get("code")
    return WebCall(
        session=str(payload.get("session_id") or ""),
        tool=str(payload.get("tool_name") or ""),
        tool_use_id=str(payload.get("tool_use_id") or ""),
        tool_input=_fields(payload.get("tool_input"), policy),
        result=result_text(response),
        agent=str(payload.get("agent_id") or ""),
        code=code if isinstance(code, int) else 0,
    )


class WebCapture:
    """The install's waiting folder of web results."""

    def __init__(self, root: Path, policy: WebCapturePolicy, speech: SpeechPolicy) -> None:
        """Captures under ``root``, written as ``policy`` says, masked by ``speech``'s rule."""
        self._root = root
        self._policy = policy
        self._speech = speech

    def path_of(self, call: WebCall) -> Path:
        """Where a call's capture lives."""
        return self._root / call.session / f"{call.capture_id()}{CAPTURE_SUFFIX}"

    def save(self, call: WebCall) -> bool:
        """Save one call masked; False when it was saved before.

        Raises:
            SetupError: When the capture cannot be written.
        """
        target = self.path_of(call)
        if target.is_file():
            return False
        encoded = call.result.encode("utf-8")
        cut = len(encoded) > self._policy.max_result_bytes
        text = encoded[: self._policy.max_result_bytes].decode("utf-8", "ignore")
        record = {
            "id": call.capture_id(),
            "session": call.session,
            "agent": call.agent,
            "tool": call.tool,
            "tool_use_id": call.tool_use_id,
            "input": {k: scrub_prose(v, self._speech)[0] for k, v in call.tool_input.items()},
            "result": scrub_prose(text, self._speech)[0],
            "cut": cut,
            "code": call.code,
            "at": call.at or datetime.now(UTC).isoformat(),
        }
        self._write(target, json.dumps(record, ensure_ascii=False))
        return True

    def _write(self, target: Path, text: str) -> None:
        temporary = target.with_suffix(TEMPORARY_SUFFIX)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            descriptor = os.open(temporary, flags, self._policy.file_mode)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(text)
            temporary.replace(target)
        except OSError as exc:
            with contextlib.suppress(OSError):
                temporary.unlink()
            raise SetupError(f"web capture {target.name} cannot be written") from exc

    def mark_failed(self, call: WebCall, reason: str) -> None:
        """Leave a marker for a call whose save failed, so ``web-rescue`` lists it.

        Raises:
            SetupError: When even the marker cannot be written.
        """
        folder = self._root / call.session / self._policy.failed_folder
        marker = {
            "tool": call.tool,
            "tool_use_id": call.tool_use_id,
            "agent": call.agent,
            "reason": reason,
            "at": datetime.now(UTC).isoformat(),
        }
        self._write(folder / f"{call.capture_id()}{CAPTURE_SUFFIX}", json.dumps(marker))

    def waiting(self) -> list[Path]:
        """Every capture still waiting, oldest first."""
        found = self._root.glob(f"*/*{CAPTURE_SUFFIX}") if self._root.is_dir() else iter(())
        return sorted(found, key=lambda path: path.stat().st_mtime)

    def failed(self) -> list[dict[str, Any]]:
        """The markers of saves that failed and were not rescued yet."""
        if not self._root.is_dir():
            return []
        pattern = f"*/{self._policy.failed_folder}/*{CAPTURE_SUFFIX}"
        return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(self._root.glob(pattern))]

    def rescue(self, session: str, transcript: Path) -> int:
        """Save again every web call of a session from its transcripts; how many were new.

        Raises:
            SetupError: When a transcript cannot be read or a capture written.
        """
        folder = transcript.with_suffix("") / self._policy.subagent_folder
        agents = sorted(folder.glob("*.jsonl")) if folder.is_dir() else []
        saved = 0
        for path, agent in [(transcript, ""), *((p, p.stem) for p in agents)]:
            for call in calls_in(path, session, self._policy, agent):
                saved += self.save(call)
                failed = self._root / session / self._policy.failed_folder
                (failed / f"{call.capture_id()}{CAPTURE_SUFFIX}").unlink(missing_ok=True)
        return saved


def calls_in(
    transcript: Path, session: str, policy: WebCapturePolicy, agent: str = ""
) -> Iterator[WebCall]:
    """The web calls in one transcript file, each with its result; a failed call is skipped.

    Raises:
        SetupError: When the file cannot be read.
    """
    asked: dict[str, tuple[str, dict[str, str], str]] = {}
    marks = tuple(mark.encode("utf-8") for mark in policy.tool_marks)
    try:
        with transcript.open("rb") as handle:
            for raw in handle:
                if any(mark in raw for mark in marks):
                    yield from _calls_on_line(raw, session, policy, asked, agent)
    except OSError as exc:
        raise SetupError(f"web rescue cannot read {transcript.name}") from exc


def _calls_on_line(
    raw: bytes,
    session: str,
    policy: WebCapturePolicy,
    asked: dict[str, tuple[str, dict[str, str], str]],
    agent: str,
) -> Iterator[WebCall]:
    try:
        record = _object(json.loads(raw))
    except ValueError:
        return
    for item in _items(_object(record.get("message")).get("content")):
        block = _object(item)
        if block.get("type") == "tool_use" and block.get("name") in policy.tools:
            kept = _fields(block.get("input"), policy)
            asked[str(block.get("id"))] = (str(block["name"]), kept, str(record.get("timestamp")))
        elif block.get("type") == "tool_result" and str(block.get("tool_use_id")) in asked:
            use_id = str(block.get("tool_use_id"))
            tool, given, at = asked.pop(use_id)
            if not block.get("is_error"):
                text = result_text(block.get("content"))
                yield WebCall(session, tool, use_id, given, text, agent, at)


def capture_payload(payload: dict[str, Any], capture: WebCapture, policy: WebCapturePolicy) -> str:
    """Save one hook payload; what happened, never the query or the result."""
    if str(payload.get("tool_name") or "") not in policy.tools:
        return "not a web tool"
    call = call_from_payload(payload, policy)
    if not call.session:
        return "no session"
    try:
        return "saved" if capture.save(call) else "saved before"
    except SetupError as exc:
        try:
            capture.mark_failed(call, type(exc).__name__)
        except SetupError:
            return "save and marker failed"
        return "save failed, marked"


def add_web_capture_hook(parser: argparse.ArgumentParser) -> None:
    """``anamnema web-capture --web-dir DIR``, the native PostToolUse JSON on stdin."""
    parser.add_argument("--web-dir", type=Path, required=True)
    parser.add_argument("--web-policy", type=Path)
    # The chain's arguments (web_chain.add_chain_arguments) are added beside these by the CLI.


def add_web_rescue(parser: argparse.ArgumentParser) -> None:
    """``anamnema web-rescue --web-dir DIR [--session ID --transcript FILE]``."""
    parser.add_argument("--web-dir", type=Path, required=True)
    parser.add_argument("--web-policy", type=Path)
    parser.add_argument("--session", help="the session whose web searches to save again")
    parser.add_argument("--transcript", type=Path, help="that session's transcript file")


def run_web_rescue(args: argparse.Namespace) -> dict[str, Any]:
    """Without a session, the saves that failed; with one, save its web searches again from its
    transcript (and its subagents'), clearing their failure markers.

    Raises:
        SetupError: When only one of session and transcript is given, or a file cannot be read
            or written.
    """
    capture = WebCapture(args.web_dir, web_capture_policy(args.web_policy), speech_policy())
    if args.session is None and args.transcript is None:
        return {"failed": capture.failed()}
    if args.session is None or args.transcript is None:
        raise SetupError("web-rescue needs both --session and --transcript, or neither")
    return {"session": args.session, "saved": capture.rescue(args.session, args.transcript)}


def rescue_hint(payload: dict[str, Any], web_dir: Path) -> str:
    """The command that saves this session's web searches again, as the user can run it."""
    session = str(payload.get("session_id") or "<session id>")
    transcript = str(payload.get("transcript_path") or "<transcript file>")
    return f"anamnema web-rescue --web-dir {web_dir} --session {session} --transcript {transcript}"


def run_web_capture(
    args: argparse.Namespace,
    stream: TextIO,
    on_saved: Callable[[], str | None] | None = None,
) -> dict[str, Any]:
    """Never raises and never blocks: a failure is a visible, non-blocking notice.

    ``on_saved`` runs after a new capture is saved (the chain's start); a text it returns is a
    visible notice, since a capture no run will take must not pass unseen.
    """
    try:
        policy = web_capture_policy(args.web_policy)
        raw = stream.read(policy.max_input_bytes + 1)
        if len(raw.encode("utf-8")) > policy.max_input_bytes:
            raise SetupError("Claude hook input exceeds configured bound")
        capture = WebCapture(args.web_dir, policy, speech_policy())
        payload = json.loads(raw)
        outcome = capture_payload(payload, capture, policy)
    except (SetupError, json.JSONDecodeError) as exc:
        print(f"web-capture ERROR: {type(exc).__name__}", file=sys.stderr)
        return {"systemMessage": f"Web search not saved for memory: {exc}"}
    print(f"web-capture SUCCESS: {outcome}", file=sys.stderr)
    if outcome.startswith(("save failed", "save and marker")):
        hint = rescue_hint(_object(payload), args.web_dir)
        return {"systemMessage": f"Web search not saved for memory ({outcome}); run: {hint}"}
    notice = on_saved() if on_saved is not None and outcome == "saved" else None
    return {"systemMessage": notice} if notice else {}
