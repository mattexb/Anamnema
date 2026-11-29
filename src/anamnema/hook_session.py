"""What one session's prompt hook already did: the notes it brought, the context it spent, the
subject of its last search and the searches that got no answer.

Ported from the source project' hook state (``hook_state.py``, ``hooks.py`` ``_prompt_notes``, ``_deliver``
and ``_missed_notes``, 2026-11-28): without it every prompt brought the same notes again with no
ceiling. The state is one small JSON file per session under the deployment's state folder,
written whole through a temporary file, so a hook killed mid-write leaves the previous state.
"""

import fcntl
import math
import os
import re
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

from pydantic import Field, ValidationError

from anamnema.setup_config import SetupError, StrictModel

SESSION = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class MissedSearch(StrictModel):
    """A prompt's search that got no answer in time, kept for the next prompts to retry."""

    question: str
    tries: int = Field(ge=0)
    at: float


class SessionState(StrictModel):
    pushed: tuple[str, ...] = ()
    injected: int = Field(default=0, ge=0)
    last_vector: tuple[float, ...] = ()
    missed: tuple[MissedSearch, ...] = ()
    # The last tool failure searched, so the same failure again brings nothing (the source project).
    result_vector: tuple[float, ...] = ()
    # After the service failed, the tool hooks rest until this time (the source project retry_seconds);
    # a prompt never rests.
    resting_until: float = 0.0
    # The session's turns since its last review stop (the source project ``review_turns``).
    review_turns: int = Field(default=0, ge=0)
    # The concept road, per context window (the source project ``components`` and ``advised``): the
    # targets and operations already met, and how often each concept brought lessons.
    components: tuple[str, ...] = ()
    advised: dict[str, int] = {}
    # Unconfirmed concepts that fired since the last concept review, and the fired ones that
    # review still owes a decision, with the shape each was shown in (the source project 0.8.4).
    fired: tuple[str, ...] = ()
    review_owed: dict[str, str] = {}
    # The entity cards of this context window (the source project ``entity_cards``, ``entity_asked``,
    # ``action_cards``): the names whose card came, the shared names asked about, and how many
    # cards the assistant's own actions brought.
    entity_cards: tuple[str, ...] = ()
    entity_asked: tuple[str, ...] = ()
    action_cards: int = Field(default=0, ge=0)
    # The owner's messages in this session, so a subject request is logged with the message
    # it came at (the source project ``messages``).
    messages: int = Field(default=0, ge=0)
    # The carry-over a compaction owes (the source project ``unread``, ``unread_vectors``): the subject the
    # last message was on, the briefings left held as title lines, and their questions' vectors.
    carry_pending: bool = False
    # The context windows of this session (a compaction starts the next) and the message whose
    # prompt notes the turn end last judged, "window:message" (the source project ``judged``).
    windows: int = Field(default=0, ge=0)
    use_judged: str = ""
    # Where the owner's turn line last stopped counting (the source project ``line_*``): the delivery log
    # rows, the cards and the characters told so far, and the background states told (None
    # before the first line: what happened before the line existed is not news).
    line_rows: int = Field(default=0, ge=0)
    line_cards: int = Field(default=0, ge=0)
    line_injected: int = Field(default=0, ge=0)
    line_background: tuple[str, ...] | None = None
    carry_vector: tuple[float, ...] = ()
    unread: tuple[str, ...] = ()
    unread_vectors: dict[str, tuple[float, ...]] = {}


def state_path(folder: Path, session: object) -> Path | None:
    """The session's state file, or None for a session id that cannot name one safely."""
    if not isinstance(session, str) or not SESSION.fullmatch(session):
        return None
    return folder / f"{session}.recall.json"


def load_session(path: Path) -> SessionState:
    """The saved state, or a fresh one when there is none or it cannot be read."""
    try:
        return SessionState.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError, UnicodeError, ValidationError:
        return SessionState()


def save_session(path: Path, state: SessionState) -> None:
    """Write the state whole; a failed write is an error the hook reports, never a block."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        partial = path.with_suffix(f".{os.getpid()}.tmp")
        # The state holds prompt text (missed searches): private whatever folder it lands in.
        descriptor = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(state.model_dump_json())
        partial.replace(path)
    except OSError as exc:
        raise SetupError(f"recall session state not saved ({type(exc).__name__})") from None


@contextmanager
def _locked(path: Path) -> Generator[None]:
    """One writer at a time: the prompt hook and parallel tool results write the same file."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path.with_suffix(".lock"), os.O_WRONLY | os.O_CREAT, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def record_session(
    path: Path, delivered: Sequence[str], spent: int, **fields: object
) -> SessionState:
    """Add what one hook delivered to the session's current state, under the lock.

    Each hook read the state before its search; another hook may have written since. So the
    notes and the context spent are added to what is on disk now, never written back from the
    old read, and only this hook's own fields (``fields``) are replaced (two
    tool results in parallel would lose each other's update).
    """
    with _locked(path):
        current = load_session(path)
        pushed = (*current.pushed, *(i for i in delivered if i not in current.pushed))
        state = current.model_copy(
            update={"pushed": pushed, "injected": current.injected + spent, **fields}
        )
        save_session(path, state)
    return state


def cosine(first: Sequence[float], second: Sequence[float]) -> float:
    """Cosine similarity of two vectors; 0.0 when either is empty or of another length."""
    if not first or len(first) != len(second):
        return 0.0
    dot = sum(a * b for a, b in zip(first, second, strict=True))
    norm = math.sqrt(sum(a * a for a in first)) * math.sqrt(sum(b * b for b in second))
    return dot / norm if norm else 0.0


def rest_after_failure(path: Path, seconds: float) -> None:
    """The tool hooks fire many times a turn: after a failure they rest, so an outage costs one
    wait, not one per tool call (the source project ``retry_seconds``, 2026-10-26).
    """
    with _locked(path):
        state = load_session(path)
        save_session(path, state.model_copy(update={"resting_until": time.time() + seconds}))


def remember_missed(path: Path, question: str, retries: int, kept: int) -> None:
    """Keep a prompt's search that got no answer, under the lock."""
    with _locked(path):
        save_session(path, keep_missed(load_session(path), question, retries, kept))


def resting(state: SessionState) -> bool:
    """Whether the tool hooks are still resting after a failure."""
    return time.time() < state.resting_until


def keep_missed(state: SessionState, question: str, retries: int, kept: int) -> SessionState:
    """Keep a search that got no answer: every search already waiting counts one more try, those
    that reach ``retries`` are dropped, and at most ``kept`` wait, newest last (the source project
    ``keep_missed``).
    """
    waiting = [m.model_copy(update={"tries": m.tries + 1}) for m in state.missed]
    waiting = [m for m in waiting if m.tries < retries]
    waiting.append(MissedSearch(question=question, tries=0, at=time.time()))
    return state.model_copy(update={"missed": tuple(waiting[-kept:])})


def record_action(
    path: Path, component: str | None, advised: Sequence[str], fired: Sequence[str]
) -> SessionState:
    """Add what one action hook met, under the lock: its target, the concepts that brought
    lessons (one more each) and the unconfirmed concepts it fired. Merged with what is on disk
    now, as ``record_session``, so parallel tool calls never lose each other's update.
    """
    with _locked(path):
        current = load_session(path)
        components = current.components
        if component and component not in components:
            components = (*components, component)
        counts = dict(current.advised)
        for concept in advised:
            counts[concept] = counts.get(concept, 0) + 1
        state = current.model_copy(
            update={
                "components": components,
                "advised": counts,
                "fired": (*current.fired, *(c for c in fired if c not in current.fired)),
            }
        )
        save_session(path, state)
    return state


def count_message(path: Path) -> int:
    """One more owner message, under the lock; the count after it (the source project ``messages``)."""
    with _locked(path):
        current = load_session(path)
        save_session(path, current.model_copy(update={"messages": current.messages + 1}))
    return current.messages + 1


def new_window(path: Path) -> SessionState:
    """Forget what the compaction took out of the context (the source project ``session_start``): the
    notes brought, the context spent, the last subjects searched and the concept road's
    targets and counts. The concept review owed and the searches still missed are kept.
    """
    with _locked(path):
        before = load_session(path)
        state = before.model_copy(
            update={
                # The subject the last message was on, so the first prompt after it brings back
                # only the briefings on it (the source project ``_leave_unread``).
                "carry_pending": True,
                "carry_vector": before.last_vector,
                "windows": before.windows + 1,
                "unread": (),
                "unread_vectors": {},
                "pushed": (),
                "injected": 0,
                "last_vector": (),
                "result_vector": (),
                "components": (),
                "advised": {},
                "entity_cards": (),
                "entity_asked": (),
                "action_cards": 0,
                # The next message is the first after the compaction: the subject is asked again.
                "messages": 0,
            }
        )
        save_session(path, state)
    return state


def record_cards(
    path: Path, brought: Sequence[str], asked: Sequence[str], own: bool
) -> SessionState:
    """Add the cards one hook brought and the shared names it asked about, under the lock; an
    action's own cards also count against its window budget."""
    with _locked(path):
        current = load_session(path)
        new = [name for name in brought if name not in current.entity_cards]
        state = current.model_copy(
            update={
                "entity_cards": (*current.entity_cards, *new),
                "entity_asked": (
                    *current.entity_asked,
                    *(a for a in asked if a not in current.entity_asked),
                ),
                "action_cards": current.action_cards + (len(new) if own else 0),
            }
        )
        save_session(path, state)
    return state
