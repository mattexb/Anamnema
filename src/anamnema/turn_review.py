"""Stop: the turn-end review that makes the assistant check its memory against the sources.

Ported from the source project (7b8d1c9, alignment feature 3, 2026-11-28): ``hooks.py`` ``stop``,
``checkreview.py``, ``checkqueue.py`` (here ``check_queue``), ``review_pace.py``,
``stopgate.py`` (here ``stop_gate``), ``stalecheck.py`` (here ``stale_check``) and the
housekeeping line of ``cli/hook_events.py``. Before it Anamnema had ``check`` and ``source`` but
nothing made the assistant use them (the source project, 2026-11-02: 0 checks in a day while about 20
briefing suspects sat untouched).

At every turn end, in this order:

- a memory line the assistant's last message called stale or wrong, among the notes brought in
  this session, is put on a page to settle now (``stale_check``);
- the suspect notes of the briefings the session holds join the to-check list, and the entries
  whose note was checked since they were queued, or is gone, are settled (``check_queue``);
- once every ``review_every_turns`` turns of the session (a review stop), unless a job this
  session launched is still running or the turn answers the owner's go (``stop_gate``), the
  next ``check_batch`` entries and up to ``review_notes`` never-fading notes brought to the
  session (rules, failures, principles) are put on a page to check.

Each page is one line pointing at its file, holding the turn open once (Claude Code's Stop
``decision: block``), with the housekeeping line that keeps the chat free of the review. Nothing
is decided here: the assistant reads each source and records a check, or defers the entry with
``anamnema flag --defer``. A turn already held open is never held again.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Any, Self, TextIO, cast

from pydantic import Field, JsonValue, ValidationError, model_validator

from anamnema import check_queue, concept_review, oddities, recall_hook, review_pace
from anamnema.archive_models import digest
from anamnema.briefing_files import brief_file_policy
from anamnema.briefing_refresh import RefreshDeployment
from anamnema.briefing_stack import StackState, stack_policy
from anamnema.delivery_log import turn_notes
from anamnema.entity_review import entity_review
from anamnema.hook_merge import HookBinding
from anamnema.hook_session import load_session, record_session, state_path
from anamnema.image_policy import image_policy
from anamnema.images_capture import stop_line
from anamnema.lesson_review import lesson_review
from anamnema.private_files import PrivateFiles
from anamnema.recall_hook import Fetch, RecallDeployment, recall_deployment
from anamnema.retrieval_config import load_retrieval
from anamnema.service_config import load_service
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.stale_check import stale_review
from anamnema.stop_gate import read_gate
from anamnema.turn_line import owner_line


def check_usage(instance: str, state_dir: Path) -> str:
    """The check command as the assistant runs it: its instance, and the state folder where the
    verdict's turn is kept so the next review does not ask about the note again."""
    return (
        f"anamnema check --instance {instance} --state-dir {state_dir} --file <check.json> "
        "(outcome right|partly|wrong|outdated, against the source record ids, a reason saying "
        "what the source says; partly carries the full corrected text in rewrite)"
    )


READING = (
    "brought to you in this session and never fading: read it with its source and say whether "
    "it still holds (right), needs new words (partly, with rewrite), was replaced (outdated) or "
    "was never true (wrong)"
)
FILES = PrivateFiles(0o700, 0o600, ".turn-review-")


class TurnReviewPolicy(StrictModel):
    """the source project' hook settings for the turn-end review, under the same names."""

    native_event: Nonempty
    max_input_bytes: int = Field(gt=0)
    request_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    hook_timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    max_response_bytes: int = Field(gt=0)
    check_queue_file: Nonempty
    check_batch: int = Field(gt=0)
    check_go_words: tuple[Nonempty, ...]
    check_go_window_words: int = Field(gt=0)
    check_task_stale_hours: float = Field(gt=0)
    review_every_turns: int = Field(gt=0)
    review_verdict_turns: int = Field(gt=0)
    review_notes: int = Field(ge=0)
    fade_exempt_kinds: tuple[Nonempty, ...]
    housekeeping_reply: str
    line_characters: int = Field(gt=0)
    max_notes_read: int = Field(gt=0, le=64)
    max_note_calls: int = Field(gt=0)
    stale_words: tuple[Nonempty, ...]
    stale_memory_words: tuple[Nonempty, ...]
    stale_ignore_phrases: tuple[Nonempty, ...]
    stale_general_words: tuple[Nonempty, ...]
    stale_specific_words: tuple[Nonempty, ...]
    stale_lookback_words: int = Field(ge=0)
    stale_following_sentences: int = Field(ge=0)
    stale_word_length: int = Field(gt=0)
    stale_min_overlap: int = Field(gt=0)
    stale_review_limit: int = Field(gt=0)
    stale_rejudge_hours: float = Field(ge=0)
    stale_id_characters: int = Field(gt=0)
    stale_named_rejudge_minutes: float = Field(ge=0)
    # The concept review page shows at most this many proposals (the source project).
    concept_review_limit: int = Field(gt=0)
    # The oddity report at the review stop and its log in the state folder.
    oddity_report: bool = False
    oddity_log_file: Nonempty = "oddities.jsonl"
    oddity_session_env: str = ""
    # The picture policy whose pending_dir keeps pasted pictures; None reads the packaged one,
    # which names no folder, so nothing is saved until the operator names one.
    images_policy: Path | None = None

    @model_validator(mode="after")
    def request_inside_hook(self) -> Self:
        if self.request_timeout_seconds >= self.hook_timeout_seconds:
            raise ValueError("the service request must end before the hook timeout")
        return self


class ReviewSettings(TurnReviewPolicy):
    """The policy with the deployment's state folder, as the stale check reads them."""

    state_dir: Path


def turn_review_policy(path: Path | None = None) -> TurnReviewPolicy:
    try:
        text = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/turn_review.json").read_text(encoding="utf-8")
        )
        return TurnReviewPolicy.model_validate_json(text)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid turn review policy ({type(exc).__name__})") from exc


def review_binding(
    executable: Path,
    deployment: Path,
    refresh: Path,
    policy: TurnReviewPolicy,
) -> HookBinding:
    """The Stop group the installer owns for the turn-end review."""
    if not all(p.is_absolute() for p in (executable, deployment, refresh)):
        raise SetupError("turn review paths must be absolute")
    return HookBinding(
        event=policy.native_event,
        command=(
            str(executable),
            "review-hook",
            "--deployment",
            str(deployment),
            "--briefings",
            str(refresh),
        ),
        timeout_seconds=policy.hook_timeout_seconds,
    )


class ServiceNotes:
    """The note reads the review needs, through the memory service's batch route.

    One call reads up to ``max_notes_read`` notes, and each note is read once per turn end
    (one call per note met the shared rate limit and the Stop timeout; the source project reads the
    store in one query). At most ``max_note_calls`` calls are made per turn end.
    """

    def __init__(
        self,
        url: str,
        bearer: str,
        ask: Fetch,
        policy: TurnReviewPolicy,
        concepts_url: str | None = None,
    ) -> None:
        self.url, self.bearer, self.ask, self.policy = url, bearer, ask, policy
        self.concepts_url = concepts_url
        self.questions_url: str | None = None
        self.conflicts_url: str | None = None
        self.usefulness_url: str | None = None
        self._read: dict[str, dict[str, Any] | None] = {}
        self._calls = 0
        self._unconfirmed: list[dict[str, Any]] | None = None

    def entity_questions(self) -> dict[str, list[dict[str, Any]]]:
        """The open entity questions, at most ``concept_review_limit`` of each (the source project)."""
        if self.questions_url is None:
            raise SetupError("the entity review needs the service's questions route")
        body: dict[str, JsonValue] = {"limit": self.policy.concept_review_limit}
        found = self.ask(self.questions_url, body, self.bearer, self.policy)
        return {
            kind: cast(list[dict[str, Any]], found.get(kind) or [])
            for kind in ("ambiguous", "unconfirmed", "moves")
        }

    def lesson_conflicts(self) -> list[dict[str, Any]]:
        """The lessons in conflict, at most ``concept_review_limit`` (the source project 0.14.0)."""
        if self.conflicts_url is None:
            raise SetupError("the lesson review needs the service's conflicts route")
        body: dict[str, JsonValue] = {"limit": self.policy.concept_review_limit}
        found = self.ask(self.conflicts_url, body, self.bearer, self.policy)
        return cast(list[dict[str, Any]], found.get("conflicts") or [])

    def usefulness(self, answer: str, notes: list[str], first: bool) -> dict[str, Any]:
        """Judge one message's prompt notes against its answer, through the service."""
        if self.usefulness_url is None:
            raise SetupError("the use judgement needs the service's usefulness route")
        body: dict[str, JsonValue] = {
            "answer": answer,
            "notes": list[JsonValue](notes),
            "first": first,
        }
        return self.ask(self.usefulness_url, body, self.bearer, self.policy)

    def unconfirmed(self) -> list[dict[str, Any]]:
        """The memory's unconfirmed proposals, read once per turn end."""
        if self._unconfirmed is None:
            if self.concepts_url is None:
                raise SetupError("the concept review needs the service's concepts route")
            body: dict[str, JsonValue] = {"unconfirmed_only": True}
            found = self.ask(self.concepts_url, body, self.bearer, self.policy)
            self._unconfirmed = cast(list[dict[str, Any]], found.get("concepts") or [])
        return self._unconfirmed

    def _fetch(self, ids: list[str]) -> None:
        wanted = [i for i in dict.fromkeys(ids) if i not in self._read]
        size = self.policy.max_notes_read
        for at in range(0, len(wanted), size):
            if self._calls >= self.policy.max_note_calls:
                return
            chunk = wanted[at : at + size]
            self._calls += 1
            body: dict[str, JsonValue] = {"notes": list[JsonValue](chunk)}
            found = self.ask(self.url, body, self.bearer, self.policy)
            notes = cast(list[dict[str, Any]], found.get("notes") or [])
            by_id = {str(n.get("id")): n for n in notes}
            for identity in chunk:
                self._read[identity] = by_id.get(identity)

    def notes(self, ids: list[str]) -> list[dict[str, Any]]:
        """Stored notes by id; a gone note, or one past the call budget, is left out."""
        self._fetch(ids)
        return [n for i in ids if (n := self._read.get(i)) is not None]

    def judged_at(self, ids: list[str]) -> dict[str, str]:
        """When each note was last checked; "" when it is gone, and left out when never checked
        or not read this turn."""
        self._fetch(ids)
        judged: dict[str, str] = {}
        for identity in ids:
            if identity not in self._read:
                continue
            note = self._read[identity]
            if note is None:
                judged[identity] = ""
            elif note.get("checked_at"):
                judged[identity] = str(note["checked_at"])
        return judged


def held_reviews(refresh: RefreshDeployment, session: str) -> list[Path]:
    """The review files of the briefings this session holds."""
    policy, folder = stack_policy(), refresh.stack_root
    state_file = folder / digest([refresh.instance, session]) / policy.state_file
    try:
        raw = FILES.read(state_file, policy.max_state_bytes)
        state = StackState.model_validate_json(raw)
    except OSError, ValidationError, SetupError:
        return []
    review = brief_file_policy().review_file
    root = refresh.briefing_root / digest(refresh.instance)
    held = {item.briefing for item in state.held.values() if not item.dropped}
    return [root / identity / review for identity in sorted(held)]


def readings(
    notes: list[dict[str, Any]], policy: TurnReviewPolicy, known: dict[str, int], now: int
) -> list[check_queue.Entry]:
    """The notes owed a periodic reading: live notes of a kind that never fades, with no
    verdict in the last ``review_verdict_turns`` turns, at most ``review_notes``.
    """
    owed = [
        note
        for note in notes
        if str(note.get("kind") or "") in policy.fade_exempt_kinds
        and str(note.get("status") or "active") == "active"
        and not note.get("repeat_of")
        and not review_pace.held(str(note["id"]), known, now, policy.review_verdict_turns)
    ]
    return [
        check_queue.Entry(str(n["id"]), READING, check_queue.SOURCE_READING)
        for n in sorted(owed, key=lambda n: str(n["id"]))[: policy.review_notes]
    ]


def check_page(
    store: ServiceNotes,
    policy: TurnReviewPolicy,
    state_dir: Path,
    turn: dict[str, Any],
) -> str | None:
    """Fill and settle the to-check list; at a review stop with the gate open, its next batch."""
    queue = state_dir / policy.check_queue_file
    entries = check_queue.load(queue)
    check_queue.add(entries, check_queue.review_suspects(turn["reviews"], turn["session"]))
    known, now = review_pace.verdicts(state_dir), review_pace.turns(state_dir)
    if turn["due"]:
        check_queue.add(entries, readings(store.notes(turn["pushed"]), policy, known, now))
    open_ids = sorted(
        {e.note for e in entries if e.state in (check_queue.PENDING, check_queue.CLAIMED)}
    )
    if open_ids:
        held = frozenset(
            n for n in open_ids if review_pace.held(n, known, now, policy.review_verdict_turns)
        )
        check_queue.settle(entries, store.judged_at(open_ids), held)
    gate = read_gate(
        turn["transcript"],
        policy.check_go_words,
        policy.check_go_window_words,
        policy.check_task_stale_hours,
        datetime.now(UTC),
        state_dir / f"{turn['session']}.gate.json",
    )
    if not turn["due"] or not gate.open:
        check_queue.save(queue, entries)
        return None
    shown = check_queue.batch(entries, policy.check_batch)
    check_queue.save(queue, entries)
    if not shown:
        return None
    remaining = sum(1 for e in entries if e.state == check_queue.PENDING and e not in shown)
    lines = check_queue.batch_page(shown, remaining, check_usage(turn["instance"], state_dir))
    if gate.unreconciled:
        lines += ["", f"Unreconciled jobs (no end notice): {', '.join(gate.unreconciled)}"]
    page = state_dir / f"{turn['session']}.check-review.md"
    page.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return f"Memory: {len(shown)} note(s) to check against their sources now: {page}"


def turn_end(
    payload: dict[str, Any],
    deployment: RecallDeployment,
    refresh: RefreshDeployment | None,
    policy: TurnReviewPolicy,
    store: ServiceNotes,
) -> str | None:
    """The pages this turn end asks for, as one block reason, or None."""
    session = payload.get("session_id")
    state_dir = deployment.state_dir
    path = state_path(state_dir, session) if state_dir else None
    if path is None or state_dir is None:
        return None
    page = state_dir / f"{session}.concept-review.md"
    owed = _owed(path, store, page)
    # Pasted pictures are saved at every turn end and asked about until each one is kept or
    # dropped, a held turn included, as the source project ``stop_context`` does.
    pasted = stop_line(payload, image_policy(policy.images_policy), deployment.instance)
    if payload.get("stop_hook_active"):
        # A held turn ends only when every fired concept of the review has its decision
        # (the source project 0.8.4) and every pasted picture its own; nothing else is asked of it.
        if not pasted:
            return owed
        return "\n".join(part for part in (owed, pasted, policy.housekeeping_reply) if part)
    review_pace.count_turn(state_dir)
    judge_use(path, payload, store)
    state = load_session(path)
    due = review_pace.due(state.review_turns + 1, policy.review_every_turns)
    record_session(path, (), 0, review_turns=0 if due else state.review_turns + 1)
    recent = list(state.pushed[-policy.max_notes_read :])
    settings = ReviewSettings(**policy.model_dump(), state_dir=state_dir)
    stale = stale_review(
        store,
        deployment.instance,
        settings,
        str(session),
        payload,
        (recent, []),
        datetime.now(UTC),
    )
    turn = {
        "instance": deployment.instance,
        "session": str(session),
        "due": due,
        "pushed": recent,
        "reviews": held_reviews(refresh, str(session)) if refresh else [],
        "transcript": Path(str(payload.get("transcript_path") or "")),
    }
    checks = check_page(store, policy, state_dir, turn)
    concepts = owed
    fired = load_session(path).fired
    if due and owed is None and fired:
        # A review still owed is asked again before a new one is written.
        line, shown = concept_review.review_page(
            fired, store.unconfirmed(), policy.concept_review_limit, page
        )
        record_session(path, (), 0, fired=(), review_owed=shown)
        concepts = line
    # The entity questions come at a review stop too, once per new set (the source project).
    entities = (
        entity_review(store.entity_questions, deployment.instance, state_dir) if due else None
    )
    # The lessons in conflict, held back until settled, once per new set.
    conflicts = (
        lesson_review(store.lesson_conflicts, deployment.instance, state_dir) if due else None
    )
    # The oddity question comes at a review stop when the policy turns it on.
    oddity = oddities.prompt() if due and policy.oddity_report else None
    parts = (stale, checks, concepts, entities, conflicts, oddity, pasted)
    asked = "\n".join(part for part in parts if part)
    if not asked:
        return None
    return "\n".join(part for part in (asked, policy.housekeeping_reply) if part)


def judge_use(path: Path, payload: dict[str, Any], store: ServiceNotes) -> None:
    """Count whether this message's prompt notes were used, once per message (the source project noise
    fix part 2): a turn held open stops again with a new answer, which may use a note, but the
    notes came once, so their delivery is counted once. A failure never blocks the turn."""
    state = load_session(path)
    answer = str(payload.get("last_assistant_message") or "")
    notes = turn_notes(path, state.messages, state.windows)
    if not notes or not answer.strip():
        return
    key = f"{state.windows}:{state.messages}"
    try:
        store.usefulness(answer, notes, state.use_judged != key)
    except (SetupError, OSError) as exc:
        print(f"use not judged: {exc}", file=sys.stderr)
        return
    record_session(path, (), 0, use_judged=key)


def _owed(path: Path, store: ServiceNotes, page: Path) -> str | None:
    """The pointer to the last concept review while a fired proposal in it has no decision."""
    state = load_session(path)
    if not state.review_owed:
        return None
    owed = concept_review.still_owed(state.review_owed, store.unconfirmed())
    if owed != state.review_owed:
        record_session(path, (), 0, review_owed=owed)
    return concept_review.owed_line(owed, page)


def run_review(
    stream: TextIO,
    deployment: RecallDeployment,
    refresh: RefreshDeployment | None,
    policy: TurnReviewPolicy,
    ask: Fetch = recall_hook.fetch,
) -> dict[str, Any]:
    """Native Stop output: a block pointing at the review pages, or nothing; never an error."""
    raw = stream.read(policy.max_input_bytes + 1)
    try:
        if len(raw.encode("utf-8")) > policy.max_input_bytes:
            raise SetupError("Claude hook input exceeds configured bound")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or not recall_hook.in_session_folder(
            cast(dict[str, Any], payload).get("cwd")
        ):
            return {}
        service = load_service(deployment.service_config)
        url = service.bind.url(service.notes_batch_path)
        concepts = service.bind.url(service.concepts_path)
        bearer = recall_hook.service_bearer(deployment, service)
        store = ServiceNotes(url, bearer, ask, policy, concepts)
        base = service.bind.url()
        store.questions_url = f"{base}{service.entity_questions_path}"
        store.conflicts_url = f"{base}{service.lesson_conflicts_path}"
        store.usefulness_url = f"{base}{service.usefulness_path}"
        reason = turn_end(cast(dict[str, Any], payload), deployment, refresh, policy, store)
        told = turn_told(cast(dict[str, Any], payload), deployment, refresh)
    except (SetupError, json.JSONDecodeError, OSError) as exc:
        print(f"review ERROR: {exc}", file=sys.stderr)
        return {"systemMessage": f"Memory turn review skipped: {exc}"}
    print("review SUCCESS", file=sys.stderr)
    answer: dict[str, Any] = {"decision": "block", "reason": reason} if reason else {}
    # The owner's turn line: shown in the owner's chat, never given to the assistant (the source project).
    return {**answer, "systemMessage": told} if told else answer


def turn_told(
    payload: dict[str, Any], deployment: RecallDeployment, refresh: RefreshDeployment | None
) -> str | None:
    """The owner's turn line for this session, or None (the source project ``turn_line``)."""
    if deployment.state_dir is None:
        return None
    session = str(payload.get("session_id") or "")
    path = state_path(deployment.state_dir, session)
    if path is None:
        return None
    rebuilds = refresh.state_directory if refresh is not None else None
    budget = (recall_hook.recall_policy().session_characters, load_retrieval().characters_per_token)
    return owner_line(path, (rebuilds, deployment.instance, session), budget)


def add_review_hook(parser: argparse.ArgumentParser) -> None:
    """``anamnema review-hook --deployment FILE [--briefings FILE] [--review-policy FILE]``."""
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--briefings", type=Path, help="the briefing refresh deployment")
    parser.add_argument("--review-policy", type=Path)


def run_review_hook(args: argparse.Namespace, stream: TextIO) -> dict[str, Any]:
    """Never raises and never blocks on a bad deployment: a visible notice instead."""
    try:
        policy = turn_review_policy(args.review_policy)
        deployment = recall_deployment(args.deployment)
        refresh = (
            RefreshDeployment.model_validate_json(args.briefings.read_text(encoding="utf-8"))
            if args.briefings
            else None
        )
    except (SetupError, OSError, ValidationError) as exc:
        return {"systemMessage": f"Memory turn review skipped: {exc}"}
    return run_review(stream, deployment, refresh, policy)


def add_flag(parser: argparse.ArgumentParser) -> None:
    """``anamnema flag --deployment FILE --note ID --reason TEXT [--defer]``."""
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--note", required=True)
    parser.add_argument("--reason", required=True)
    parser.add_argument("--defer", action="store_true", help="the source cannot be read now")
    parser.add_argument("--review-policy", type=Path)


def run_flag(args: argparse.Namespace) -> dict[str, Any]:
    """Queue a suspect note for a check of its source, or defer its open entries with a reason.

    the source project ``flag`` (checkqueue.py): a suspicion stays one until a source settles it.
    """
    policy = turn_review_policy(args.review_policy)
    deployment = recall_deployment(args.deployment)
    if deployment.state_dir is None or not args.reason.strip():
        raise SetupError("flag needs the deployment's state_dir and a reason")
    queue = deployment.state_dir / policy.check_queue_file
    entries = check_queue.load(queue)
    if args.defer:
        changed = check_queue.defer(entries, args.note, args.reason.strip())
    else:
        changed = check_queue.add(
            entries,
            [check_queue.Entry(args.note, args.reason.strip(), check_queue.SOURCE_FLAG)],
        )
    check_queue.save(queue, entries)
    return {"note": args.note, "changed": changed, "counts": check_queue.counts(entries)}
