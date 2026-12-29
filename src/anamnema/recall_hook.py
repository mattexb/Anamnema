"""UserPromptSubmit: bring the memory's source-linked notes for this prompt into the session.

The hook asks the running memory service, never opens the stores itself, so a prompt costs one
local HTTP call. The bearer comes from the project keyring through the service's own access
selector for this instance. An outage, a refusal or an empty answer adds no context and never
blocks the prompt; an outage is named once in a visible system message.
"""

import argparse
import http.client
import json
import re
import sys
import time
import urllib.parse
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any, Literal, NamedTuple, Protocol, Self, TextIO, cast

from pydantic import Field, JsonValue, ValidationError, model_validator

from anamnema import check_queue, delivery_receipt
from anamnema.briefing_stack import over_aim
from anamnema.carryover import Carry, carry_context
from anamnema.delivery_log import PROMPT_CHANNEL, record_delivery
from anamnema.dialogue import recent_dialogue, split_quoted
from anamnema.finish_names import RECALL_NAMES, read_named
from anamnema.hook_merge import HookBinding
from anamnema.hook_session import (
    MissedSearch,
    cosine,
    load_session,
    record_session,
    remember_missed,
    state_path,
)
from anamnema.ingest_config import archive_settings
from anamnema.mention_hook import first_mentions
from anamnema.note_origin import origin
from anamnema.picture_lines import PICTURE, picture_mark
from anamnema.secret_service import SecretService
from anamnema.service_config import ServiceSettings, load_service
from anamnema.setup_config import Nonempty, SetupError, StrictModel, load_config, load_policy
from anamnema.subject_reminder import subject_reminder
from anamnema.web_notes import WEB_KIND, WebNotesPolicy, cap_web, web_line, web_notes_policy

WORD = re.compile(r"\w+")
# Text a prompt quotes rather than says.
FENCED = re.compile(r"```(?:(?!```)(?!\n\Z).)*(?:```|$)", re.DOTALL)
QUOTED_LINE = re.compile(r"^\s*>.*$", re.MULTILINE)
QUOTED_SPAN = re.compile(r"\"[^\"\n]+\"|“[^”\n]+”")
UNREACHABLE = "memory service unreachable"
HTTP_ERROR_FIRST = 400


class HookPolicy(StrictModel):
    """What every hook that asks the memory service shares: its input bound and its time.

    The service request must end before Claude Code's hook timeout, or the hook is killed with
    the answer on the way.
    """

    max_input_bytes: int = Field(gt=0)
    request_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    hook_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def request_inside_hook(self) -> Self:
        if self.request_timeout_seconds >= self.hook_timeout_seconds:
            raise ValueError("the service request must end before the hook timeout")
        return self


def read_hook_input(stream: TextIO, max_bytes: int) -> Any:
    """The hook's JSON input, refused past ``max_bytes``.

    Raises:
        SetupError: When the input is longer than ``max_bytes``.
        json.JSONDecodeError: When it is not JSON.
    """
    raw = stream.read(max_bytes + 1)
    if len(raw.encode("utf-8")) > max_bytes:
        raise SetupError("Claude hook input exceeds configured bound")
    return json.loads(raw)


class RecallPolicy(HookPolicy):
    native_event: Literal["UserPromptSubmit"]
    native_fields: dict[Literal["event", "prompt", "cwd", "session"], Nonempty]
    min_prompt_characters: int = Field(ge=0)
    min_prompt_words: int = Field(ge=0)
    max_question_characters: int = Field(gt=0)
    skip_prefixes: tuple[Nonempty, ...] = ()
    # Another session's message: not the owner's, so no subject reminder.
    peer_prefix: str = ""
    same_topic_similarity: float = Field(gt=0, le=1)
    missed_similarity: float = Field(gt=0, le=1)
    session_characters: int = Field(gt=0)
    missed_retries: int = Field(gt=0)
    missed_kept: int = Field(gt=0)
    push_similarity: float = Field(gt=0, le=1)
    # Advice kinds never brought with a prompt: they travel on the action road, as lessons and
    # linked notes before the action they matter for.
    prompt_skip_kinds: tuple[Nonempty, ...] = ("failure", "principle", "rule")
    max_response_bytes: int = Field(gt=0)
    max_notes: int = Field(gt=0)
    max_note_characters: int = Field(gt=0)
    max_context_bytes: int = Field(gt=0)
    header: Nonempty
    # The prompt's meaning: its own words weigh ``request_weight``, and what it quotes plus its
    # last ``dialogue_messages`` dialogue messages (within ``dialogue_characters``, read from at
    # most ``dialogue_bytes`` of the transcript's end) weigh the rest; the context sent is its
    # last ``context_characters``. 1.0 searches the prompt alone, as typed. Optional, so an
    # operator file written before them still loads.
    request_weight: float = Field(default=1.0, gt=0, le=1)
    dialogue_messages: int = Field(default=0, ge=0)
    dialogue_characters: int = Field(default=0, ge=0)
    dialogue_bytes: int = Field(default=4_000_000, gt=0)
    context_characters: int = Field(default=2000, gt=0)
    transcript_field: Nonempty = "transcript_path"


def prompt_meaning(prompt: str, payload: dict[str, Any], policy: RecallPolicy) -> tuple[str, str]:
    """The words to search and the context weighed with them: the prompt alone at weight 1."""
    if policy.request_weight >= 1:
        return prompt, ""
    request, quoted = split_quoted(prompt)
    dialogue = recent_dialogue(
        Path(str(payload.get(policy.transcript_field) or "")),
        policy.dialogue_messages + 1,
        policy.dialogue_characters,
        policy.dialogue_bytes,
    )
    if dialogue and dialogue[-1].strip() == prompt.strip():
        dialogue.pop()  # the prompt itself is already the transcript's last line
    context = "\n".join([quoted, *dialogue[-policy.dialogue_messages :]]).strip()
    return request or prompt, context[-policy.context_characters :]


class RecallDeployment(StrictModel):
    """Which assistant asks, and the nonsecret files that locate its service and keyring."""

    instance: Nonempty
    cwd: Path
    config: Path
    archive_config: Path | None = None
    service_config: Path | None = None
    # Where each session's hook state lives; without it every prompt is searched afresh.
    state_dir: Path | None = None
    # Where the session's briefings are held, so the subject question names them.
    briefing_root: Path | None = None
    stack_root: Path | None = None
    # The finishing pass's configuration, so a compaction rebuilds the held briefings.
    finish_config: Path | None = None
    # The continuity deployment the session's briefing reads are owed under (carry-over).
    continuity_config: Path | None = None
    # Where the loop check of each window closed by a compaction is written.
    loop_reports: Path | None = None
    # The memory log each hook run appends one line to, for ``usage``.
    log_file: Path | None = None
    # The store's memory configuration, for the commands a hook starts (the loop check).
    memory_config: Path | None = None

    @model_validator(mode="after")
    def explicit_paths(self) -> Self:
        paths = [
            self.cwd,
            self.config,
            self.archive_config,
            self.service_config,
            self.state_dir,
            self.briefing_root,
            self.stack_root,
            self.finish_config,
            self.continuity_config,
            self.loop_reports,
            self.log_file,
            self.memory_config,
        ]
        if any(path is not None and not path.is_absolute() for path in paths):
            raise ValueError("recall deployment paths must be absolute")
        # The loop check reads the store; without its memory configuration it would read the
        # packaged one and find nothing without saying so.
        if self.loop_reports is not None and self.memory_config is None:
            raise ValueError("loop_reports needs memory_config")
        return self


def recall_policy(path: Path | None = None) -> RecallPolicy:
    return load_policy(
        RecallPolicy, "recall_hook.json", path, "invalid recall hook policy ({kind})"
    )


def recall_deployment(path: Path, *, migrate: bool = False) -> RecallDeployment:
    """The deployment; with ``migrate`` its 0.2.0 names are read renamed, in memory only."""
    try:
        raw = read_named(path.read_bytes(), RECALL_NAMES, "recall deployment", migrate=migrate)
        return RecallDeployment.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid recall deployment ({type(exc).__name__})") from exc


def recall_binding(
    executable: Path, deployment: Path, policy: RecallPolicy, policy_file: Path | None = None
) -> HookBinding:
    """The one UserPromptSubmit group the installer owns for recall."""
    if not executable.is_absolute() or not deployment.is_absolute():
        raise SetupError("recall hook paths must be absolute")
    extra = ("--recall-policy", str(policy_file)) if policy_file else ()
    return HookBinding(
        event=policy.native_event,
        command=(str(executable), "recall-hook", "--deployment", str(deployment), *extra),
        timeout_seconds=policy.hook_timeout_seconds,
    )


def in_session_folder(cwd: object) -> bool:
    """Whether a hook names the absolute folder its Claude session works in.

    The memory serves the user in every project: a session is not
    tied to the deployment ``cwd``, which is only where the services and workers run.
    The clean VM test of 0.3.0 found recall, notes and lessons silent in every real
    project while they were tied to it. A hook with no usable folder stays quiet.
    """
    return isinstance(cwd, str) and bool(cwd) and Path(cwd).is_absolute()


def in_sub_agent(data: dict[str, Any]) -> bool:
    """Whether a hook fires inside a sub-agent, which starts fresh: no notes and no lessons."""
    return bool(data.get("agent_id"))


def question_of(payload: object, deployment: RecallDeployment, policy: RecallPolicy) -> str | None:
    """The prompt to search for, or None when this prompt asks for no recall."""
    prompt = prompt_of(payload, deployment, policy)
    if prompt is None or len(prompt) < policy.min_prompt_characters:
        return None
    # A request too short to carry a subject ("yes, fix it") brings nothing, its quoted or
    # pasted text left out of the count (in one measured evening,
    # messages under 8 words brought 19 of 93 notes).
    if len(WORD.findall(own_words(prompt))) < policy.min_prompt_words:
        return None
    return prompt[: policy.max_question_characters]


def prompt_of(payload: object, deployment: RecallDeployment, policy: RecallPolicy) -> str | None:
    """The owner's prompt, or None for a hook without a folder or a skipped prefix.

     A short prompt still names people: a name brings its card whatever the prompt's length
    .
    """
    if not isinstance(payload, dict):
        raise SetupError("Claude hook input must be an object")
    data = cast(dict[str, Any], payload)
    fields = policy.native_fields
    if data.get(fields["event"]) != policy.native_event:
        raise SetupError("Claude hook event does not match the recall handler")
    if not in_session_folder(data.get(fields["cwd"])):
        return None
    prompt = data.get(fields["prompt"])
    if not isinstance(prompt, str):
        raise SetupError("UserPromptSubmit requires prompt text")
    prompt = prompt.strip()
    if not prompt or prompt.startswith(policy.skip_prefixes):
        return None
    return prompt


def own_words(prompt: str) -> str:
    """The prompt without what it quotes: fenced blocks, ``>`` lines and double-quoted spans."""
    request = FENCED.sub(" ", prompt)
    request = QUOTED_LINE.sub(" ", request)
    return QUOTED_SPAN.sub(" ", request)


class LineBounds(Protocol):
    """What note lines are bounded by; the prompt and the tool-result hooks both carry it."""

    @property
    def header(self) -> str: ...

    @property
    def max_notes(self) -> int: ...

    @property
    def max_note_characters(self) -> int: ...

    @property
    def max_context_bytes(self) -> int: ...


def _note_line(note: dict[str, Any], max_characters: int, web: WebNotesPolicy, today: str) -> str:
    """One note as one line: its text cut to the bound, and a web note in its own form."""
    text = " ".join(str(note.get("text", "")).split())
    if len(text) > max_characters:
        text = text[: max_characters - 1] + "…"
    if note.get("kind") == WEB_KIND:
        return web_line(note, text, today, web)
    said = (note.get("said_at") or "date unknown") + origin(note, date.fromisoformat(today))
    status = "" if note.get("status") in (None, "active") else f", {note['status']}"
    # A note's pictures go right after its kind, so a cut line keeps them; a found picture is a line
    # of its own, with no date. What its repeats added (a date, a source, a caveat) follows the
    # text.
    also = f" also: {'; '.join(note['also'])}." if note.get("also") else ""
    head = f"- [{note.get('kind', 'note')}{status}{picture_mark(note)}] {text}{also}"
    dated = "" if note.get("kind") == PICTURE else f" ({said})"
    return f"{head}{dated} [{note.get('id')}]"


def note_lines(
    notes: list[dict[str, Any]],
    policy: LineBounds,
    budget: int,
    suspected: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """The lines and note ids that fit; a line goes whole or not at all, in rank order.

    A note waiting on the check queue (``suspected``: id and why) says so first, so it is not
    taken for a fact.

    ``max_context_bytes`` bounds this one context, header included; ``budget`` is what is left of
    the session's and counts the note lines only, as they are spent.
    """
    lines: list[str] = []
    ids: list[str] = []
    used = len(policy.header.encode("utf-8"))
    spent = 0
    web = web_notes_policy()
    today = time.strftime("%Y-%m-%d", time.gmtime())
    for note in cap_web(notes, web.max_per_prompt)[: policy.max_notes]:
        line = _note_line(note, policy.max_note_characters, web, today)
        why = (suspected or {}).get(str(note.get("id")))
        if why is not None:
            line = check_queue.in_doubt(line, why)
        size = len(line.encode("utf-8")) + 1
        if used + size > policy.max_context_bytes or spent + size > budget:
            break
        lines.append(line)
        ids.append(str(note.get("id")))
        used += size
        spent += size
    return lines, ids


def render(result: dict[str, Any], policy: RecallPolicy) -> str:
    """Bounded plain lines, newest facts first as ranked; empty when nothing qualifies."""
    notes = shown(cast(list[dict[str, Any]], result.get("notes") or []), policy)
    lines, _ = note_lines(notes, policy, policy.max_context_bytes)
    return "\n".join([policy.header, *lines]) if lines else ""


def shown(notes: list[dict[str, Any]], policy: RecallPolicy) -> list[dict[str, Any]]:
    """The notes a prompt may bring: none of the kinds that travel on the action road."""
    return [n for n in notes if n.get("kind") not in policy.prompt_skip_kinds]


class FetchBounds(Protocol):
    """The two bounds one local service call needs; recall and action policies both carry them."""

    @property
    def request_timeout_seconds(self) -> float: ...

    @property
    def max_response_bytes(self) -> int: ...


Fetch = Callable[[str, dict[str, JsonValue], str, FetchBounds], dict[str, Any]]


def fetch(url: str, body: dict[str, JsonValue], bearer: str, policy: FetchBounds) -> dict[str, Any]:
    """One local POST; the bearer travels only in the header, never in a log or error."""
    parts = urllib.parse.urlsplit(url)
    connection_type = (
        http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    )
    connection = connection_type(
        parts.hostname or "", parts.port, timeout=policy.request_timeout_seconds
    )
    target = parts.path + (f"?{parts.query}" if parts.query else "")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {bearer}"}
    try:
        connection.request("POST", target, body=json.dumps(body).encode("utf-8"), headers=headers)
        answer = connection.getresponse()
        if answer.status >= HTTP_ERROR_FIRST:
            raise SetupError(f"memory service refused the search (HTTP {answer.status})")
        raw = answer.read(policy.max_response_bytes + 1)
    except (http.client.HTTPException, OSError) as exc:
        raise SetupError(f"memory service unreachable ({type(exc).__name__})") from None
    finally:
        connection.close()
    if len(raw) > policy.max_response_bytes:
        raise SetupError("memory service answer exceeds configured bound")
    try:
        data = json.loads(raw.decode("utf-8"))
    except UnicodeError, json.JSONDecodeError:
        raise SetupError("memory service answer is not JSON") from None
    if not isinstance(data, dict):
        raise SetupError("memory service answer is not an object")
    return cast(dict[str, Any], data)


def service_bearer(deployment: RecallDeployment, service: ServiceSettings) -> str:
    """The same instance access rule for every hook that asks the memory service."""
    access = [a for a in service.access if a.instance == deployment.instance]
    if len(access) != 1:
        raise SetupError("memory service has no access entry for this instance")
    setup = load_config(deployment.config)
    keyring = SecretService(setup.keyring, archive_settings(deployment.archive_config))
    return keyring.lookup(access[0].entry, access[0].field)


class HookSearchBounds(FetchBounds, Protocol):
    """A hook's search floor and time limit; the prompt and tool-result hooks both carry them."""

    @property
    def push_similarity(self) -> float: ...

    @property
    def hook_timeout_seconds(self) -> float: ...


class Search:
    """One hook's calls to the service, inside the hook's own time limit."""

    def __init__(self, url: str, bearer: str, ask: Fetch, started: float) -> None:
        self.url, self.bearer, self.ask, self.started = url, bearer, ask, started

    def notes(
        self, question: str, policy: HookSearchBounds, context: str = "", weight: float = 0.0
    ) -> dict[str, Any]:
        """One search with the question's vector, at the hook's own similarity floor; a context
        joins the question's meaning with ``weight``."""
        body: dict[str, JsonValue] = {
            "question": question,
            "with_vector": True,
            "min_similarity": policy.push_similarity,
        }
        if context and weight > 0:
            body.update(context=context, context_weight=weight)
        return self.ask(self.url, body, self.bearer, policy)

    def time_left_for_another(self, policy: HookSearchBounds) -> bool:
        """Whether one more call can end before the hook's own timeout."""
        spent = time.monotonic() - self.started
        return spent + policy.request_timeout_seconds < policy.hook_timeout_seconds


def vector_of(found: dict[str, Any]) -> tuple[float, ...]:
    raw: object = found.get("query_vector")
    values = cast(list[object], raw) if isinstance(raw, list) else []
    if not values or not all(isinstance(x, int | float) for x in values):
        raise SetupError("memory service answer has no query vector")
    return tuple(float(cast(float, x)) for x in values)


def retry_missed(
    waiting: tuple[MissedSearch, ...],
    vector: tuple[float, ...],
    search: Search,
    policy: RecallPolicy,
) -> tuple[list[dict[str, Any]], tuple[MissedSearch, ...]]:
    """Every search still waiting, tried against an answered prompt.

    Its notes come only while the prompt is on its subject. A search that answers leaves the
    queue either way (shown, or past its subject); one that fails again counts a
    try and stays until ``missed_retries``; one the hook's time cannot reach waits untried.
    """
    notes: list[dict[str, Any]] = []
    kept: list[MissedSearch] = []
    for earlier in waiting:
        if not search.time_left_for_another(policy):
            kept.append(earlier)
            continue
        try:
            again = search.notes(earlier.question, policy)
            earlier_vector = vector_of(again)
        except SetupError:
            if earlier.tries + 1 < policy.missed_retries:
                kept.append(earlier.model_copy(update={"tries": earlier.tries + 1}))
            continue
        if cosine(earlier_vector, vector) >= policy.missed_similarity:
            notes += cast(list[dict[str, Any]], again.get("notes") or [])
    return notes, tuple(kept)


def suspected_notes(path: Path) -> dict[str, str]:
    """The notes waiting on the check queue beside the session's state file, with why."""
    # Read here, not at the top: turn_review imports this module.
    from anamnema.turn_review import turn_review_policy

    return check_queue.doubts(path.parent / turn_review_policy().check_queue_file)


def session_context(
    question: str, path: Path, search: Search, policy: RecallPolicy, context: str = ""
) -> str:
    """The notes for a prompt that changes the subject, never one already brought this session,
    within what is left of the session's budget.

    A search that gets no answer is kept and retried at the next prompts; its notes come only
    while the new prompt is still on its subject.
    """
    state = load_session(path)
    try:
        found = search.notes(question, policy, context, 1 - policy.request_weight)
    except SetupError as exc:
        if str(exc).startswith(UNREACHABLE):
            remember_missed(path, question, policy.missed_retries, policy.missed_kept)
        raise
    vector = vector_of(found)
    same = bool(state.last_vector) and (
        cosine(vector, state.last_vector) >= policy.same_topic_similarity
    )
    notes = [] if same else list(cast(list[dict[str, Any]], found.get("notes") or []))
    earlier_notes, missed = retry_missed(state.missed, vector, search, policy)
    notes += earlier_notes
    # A note that faded (judged often, never used) no longer comes on a message.
    # Before anything is counted: a skipped kind is never delivered nor judged for its use.
    unique = {str(n.get("id")): n for n in shown(notes, policy)}.values()
    fresh = [n for n in unique if n.get("id") not in state.pushed and not n.get("faded")]
    sunk = [str(n.get("id")) for n in unique if n.get("id") not in state.pushed and n.get("faded")]
    lines, ids = note_lines(
        fresh, policy, policy.session_characters - state.injected, suspected_notes(path)
    )
    spent = sum(len(line.encode("utf-8")) + 1 for line in lines)
    record_session(
        path,
        ids,
        spent,
        last_vector=state.last_vector if same else vector,
        missed=missed,
    )
    # The notes the session's budget left out, named on the row.
    held = [str(n.get("id")) for n in fresh[: policy.max_notes] if str(n.get("id")) not in ids]
    turn = (state.messages, state.windows)
    record_delivery(path, PROMPT_CHANNEL, turn, ids, sunk, omitted_for_budget=held)
    return "\n".join([policy.header, *lines]) if lines else ""


class Carried(NamedTuple):
    """A prompt's carry-over: its text, the held briefings it showed as titles only, and whether
    it failed (then the text is the notice)."""

    text: str = ""
    titles: int = 0
    failed: bool = False


def carry_part(
    path: Path,
    deployment: RecallDeployment,
    session: str,
    embed: tuple[str, str, Fetch, FetchBounds],
    turn: tuple[str, set[str]],
    owner: bool = True,
    meaning: bool = True,
) -> Carried:
    """The carry-over of this prompt; a failure leaves the prompt as it was and says so."""
    roots = (deployment.briefing_root, deployment.stack_root, deployment.continuity_config)
    if any(root is None for root in roots):
        return Carried()
    url, bearer, ask, policy = embed

    def vectors(texts: list[str]) -> list[list[float]]:
        body: dict[str, JsonValue] = {"texts": list[JsonValue](texts)}
        found = ask(url, body, bearer, policy).get("vectors")
        if not isinstance(found, list) or len(cast(list[object], found)) != len(texts):
            raise SetupError("the embed answer does not hold one vector per question")
        rows = [cast(list[object], v) for v in cast(list[object], found) if isinstance(v, list)]
        if len(rows) != len(texts):
            raise SetupError("the embed answer holds a vector that is not a list")
        return [[float(cast(float, x)) for x in row] for row in rows]

    try:
        carry = Carry(
            (cast(Path, roots[0]), cast(Path, roots[1]), cast(Path, roots[2])),
            deployment.instance,
            session,
            vectors,
        )
        text = carry_context(path, carry, *turn, owner, meaning)
        return Carried(text, carry.titles)
    except (SetupError, OSError) as exc:
        print(f"carry-over ERROR: {exc}", file=sys.stderr)
        return Carried(f"Briefing carry-over skipped: {exc}", failed=True)


def run_recall(
    stream: TextIO,
    deployment: RecallDeployment,
    policy: RecallPolicy,
    ask: Fetch = fetch,
) -> dict[str, Any]:
    """Native output: context, nothing, or a visible non-blocking notice on failure; with what
    the prompt brought shown under it as a receipt."""
    started = time.monotonic()
    notice: str | None = None
    try:
        payload = read_hook_input(stream, policy.max_input_bytes)
        question = question_of(payload, deployment, policy)
        prompt = prompt_of(payload, deployment, policy)
        if prompt is None:
            return {}
        service = load_service(deployment.service_config)
        url = service.bind.url(service.search_path)
        bearer = service_bearer(deployment, service)
        path = (
            state_path(deployment.state_dir, payload.get(policy.native_fields["session"]))
            if deployment.state_dir
            else None
        )
        if path is None:
            if question is None:
                return {}
            context = render(ask(url, {"question": question}, bearer, policy), policy)
            # Without a session state nothing is logged: the rendered note lines are the count.
            lines = context.count("\n")
            delivered = delivery_receipt.Delivered(notes=lines)
        else:
            recorded = delivery_receipt.mark(path)
            search = Search(url, bearer, ask, started)
            session = str(payload.get(policy.native_fields["session"]))
            roots = (deployment.briefing_root, deployment.stack_root)
            peer = bool(policy.peer_prefix) and prompt.startswith(policy.peer_prefix)
            reminder = None if peer else subject_reminder(path, session, deployment.instance, roots)
            before = set(load_session(path).pushed)
            # Held briefings above the stack's aim already fill the context: no notes join them.
            full = deployment.stack_root is not None and over_aim(
                deployment.stack_root, deployment.instance, session
            )
            if question and not full:
                asked, context = prompt_meaning(question, cast(dict[str, Any], payload), policy)
                notes = session_context(asked, path, search, policy, context)
            else:
                notes = ""
            embed = (
                service.bind.url(service.embed_path),
                bearer,
                ask,
                policy,
            )
            brought = set(load_session(path).pushed) - before
            carry = carry_part(path, deployment, session, embed, (prompt, brought), not peer)
            carried = carry.text
            cards = first_mentions(
                prompt[: policy.max_question_characters],
                path,
                (
                    service.bind.url(service.mentions_path),
                    bearer,
                    ask,
                    policy,
                ),
                None,
            )
            context = "\n\n".join(part for part in (carried, reminder, notes, cards) if part)
            # The subject reminder comes with every message and is not a memory: never counted.
            other = {"briefing title": carry.titles}
            delivered = delivery_receipt.since(path, recorded, other)
            notice = carried if carry.failed else None
    except (SetupError, json.JSONDecodeError) as exc:
        print(f"recall ERROR: {exc}", file=sys.stderr)
        return {"systemMessage": f"Memory recall skipped: {exc}"}
    print("recall SUCCESS", file=sys.stderr)
    answer: dict[str, Any] = {"systemMessage": notice} if notice else {}
    if context:
        answer["hookSpecificOutput"] = {
            "hookEventName": policy.native_event,
            "additionalContext": context,
        }
    return delivery_receipt.with_receipt(answer, delivery_receipt.receipt(delivered))


def add_recall_hook(parser: argparse.ArgumentParser) -> None:
    """``anamnema recall-hook --deployment FILE [--recall-policy FILE]``, native JSON on stdin."""
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--recall-policy", type=Path)


def run_recall_hook(args: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Never raises and never blocks: a bad deployment is a visible notice, like an outage."""
    try:
        policy = recall_policy(args.recall_policy)
        deployment = recall_deployment(args.deployment)
    except SetupError as exc:
        return {"systemMessage": f"Memory recall skipped: {exc}"}
    return run_recall(stream, deployment, policy)
