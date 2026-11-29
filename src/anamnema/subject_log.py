"""What the prompt hook and ``brief-ask`` share about a session's subject: the subject policy,
the briefings a session holds, the guard against asking what one already tells, and the log.

Ported from the source project (7b8d1c9, alignment feature 12, 2026-11-28): the store-free part of
``subjects.py``. Kept apart from ``subjects`` so the prompt hook, which never loads the store
driver, can ask the subject question and log it.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any, cast

from pydantic import Field, ValidationError

from anamnema.archive_models import digest
from anamnema.briefing_files import BriefFiles
from anamnema.briefing_stack import StackPolicy, StackState
from anamnema.setup_config import Nonempty, SetupError, StrictModel

EXPOSURE = "exposure"
REQUEST = "request"
NOTHING_STORED = "nothing stored yet"
COVERED = "already covered"
ON_PAGE = "on a stored page"
STARTED = "started"
CONTINUED = "tail started"


class SubjectPolicy(StrictModel):
    """the source project's ``subject`` settings under the same names."""

    reminder_every: Annotated[int, Field(gt=0)]
    reminder: Nonempty
    candidates: Annotated[int, Field(gt=0)]
    min_similarity: Annotated[float, Field(ge=-1, le=1)]
    max_notes: Annotated[int, Field(gt=0)]
    min_hits: Annotated[int, Field(gt=0)]
    max_holder_notes: Annotated[int, Field(gt=0)]


def subject_policy(path: Path | None = None) -> SubjectPolicy:
    """The packaged subject policy, or an explicit replacement."""
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/subject.json").read_text(encoding="utf-8")
        )
        return SubjectPolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid subject policy ({type(exc).__name__})") from exc


@dataclass(frozen=True)
class Held:
    """One briefing the session holds, as a later request sees it."""

    name: str
    question: str
    status: str
    cited: tuple[str, ...]
    judged: tuple[str, ...]
    pages: tuple[tuple[str, ...], ...]
    unread: tuple[str, ...]
    selected: tuple[str, ...]
    parent: str
    # The notes past its read limit, and the selectors it was built from.
    tail: tuple[str, ...] = ()
    selectors: tuple[str, ...] = ()


def covered_by(holding: list[Held], notes: list[str]) -> Held | None:
    """The first ready held briefing that already accounted for every one of the notes: cited
    it, or read it and left it out as off its subject; it must cite at least one of them, and a
    briefing written before it recorded its citations covers nothing."""
    wanted = set(notes)
    if not wanted:
        return None
    for entry in holding:
        cited = set(entry.cited)
        if entry.status == "ready" and wanted & cited and wanted <= cited | set(entry.judged):
            return entry
    return None


def on_page(holding: list[Held], notes: list[str]) -> tuple[Held, int] | None:
    """A ready held briefing that holds every one of the notes once its further pages count, and
    the first further page with one page 1 does not deliver: stored, not yet read."""
    wanted = set(notes)
    if not wanted:
        return None
    for entry in holding:
        if entry.status != "ready" or not entry.pages:
            continue
        delivered = set(entry.cited) | set(entry.judged)
        stored = delivered | {i for cited in entry.pages for i in cited}
        if not wanted <= stored:
            continue
        for number, cited in enumerate(entry.pages, 2):
            if (wanted - delivered) & set(cited):
                return entry, number
    return None


def continuation(
    holding: list[Held], notes: list[str], asked: str = ""
) -> tuple[Held, list[str]] | None:
    """A ready held briefing that tells this subject and left notes past its read limit, with
    the ones no held build under it has taken yet; None when no such tail waits.

    The subject is asked again, so the tail is worth reading now. The briefing
    tells the subject when it cites one of the notes and either ``asked`` is its own question
    word for word or its build was given every one of them (the source project ``continuation``)."""
    wanted = set(notes)
    said = " ".join(asked.split())
    for entry in holding:
        if entry.status != "ready" or not entry.tail:
            continue
        same = bool(said) and said == " ".join(entry.question.split())
        if not (wanted & set(entry.cited) and (same or wanted <= set(entry.selected))):
            continue
        taken = {
            key.removeprefix("note:")
            for other in holding
            if other.parent == entry.name
            for key in other.selectors
            if key.startswith("note:")
        }
        left = [note for note in entry.tail if note not in taken]
        if left:
            return entry, left
    return None


def log_path(state_dir: Path, session: str) -> Path:
    """The session's subject log, beside its hook state."""
    return state_dir / f"{session}.subjects.jsonl"


def log(path: Path, event: str, message: int, **fields: Any) -> None:
    """Append one exposure or request to the session's subject log."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    row = {"event": event, "at": datetime.now(UTC).isoformat(), "message": message, **fields}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def counts(path: Path) -> dict[str, Any]:
    """What the log counts, named for what it is: exposures, requests by kind, the exposures no
    request followed at the same message, and requests that found nothing stored."""
    rows: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(cast(dict[str, Any], row))
    exposures = [r for r in rows if r.get("event") == EXPOSURE]
    requests = [r for r in rows if r.get("event") == REQUEST]
    asked = {r.get("message") for r in requests}
    shown = {e.get("message") for e in exposures}
    return {
        "exposures": len(exposures),
        "requests": len(requests),
        "requests_new": sum(1 for r in requests if not r.get("under")),
        "requests_narrower": sum(1 for r in requests if r.get("under")),
        "requests_nothing_stored": sum(1 for r in requests if r.get("outcome") == NOTHING_STORED),
        "requests_covered": sum(1 for r in requests if r.get("outcome") == COVERED),
        "requests_on_page": sum(1 for r in requests if r.get("outcome") == ON_PAGE),
        "requests_built": sum(1 for r in requests if r.get("outcome") in (STARTED, CONTINUED)),
        "requests_continued": sum(1 for r in requests if r.get("outcome") == CONTINUED),
        "requests_refocused": sum(1 for r in requests if r.get("refocus")),
        "requests_without_exposure": sum(1 for r in requests if r.get("message") not in shown),
        "no_request_exposures": sum(1 for e in exposures if e.get("message") not in asked),
        "note": "a no-request exposure is 'same' or a missed reminder; the replay measures misses",
    }


def held_line(entries: list[Held]) -> str:
    """The briefings held, by name and subject, for the reminder."""
    if not entries:
        return "none"
    return "; ".join(f"{e.name} ({e.question})" for e in entries)


def _texts(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(str(item) for item in cast(list[object], value))


def held_in(
    stack_root: Path, policy: StackPolicy, files: BriefFiles, instance: str, session: str
) -> list[Held]:
    """The briefings a session holds (their first page, not dropped), read from its stack file
    and their bundles without taking the stack's lock; a bundle that cannot be read is left out,
    never guessed. Read-only: it creates no folder, lock or state."""
    # The stack keeps each session under the digest of its assistant and session (BriefStack).
    path = stack_root / digest([instance, session]) / policy.state_file
    try:
        state = StackState.model_validate_json(path.read_text(encoding="utf-8"))
    except OSError, UnicodeError, ValidationError:
        return []
    held: list[Held] = []
    seen: set[str] = set()
    for item in state.held.values():
        if item.dropped or item.page != 1 or item.briefing in seen:
            continue
        seen.add(item.briefing)
        try:
            manifest, _ = files.read(instance, item.briefing)
        except SetupError:
            continue
        meta = manifest.metadata
        pages = meta.get("pages")
        held.append(
            Held(
                name=item.briefing,
                question=str(meta.get("subject") or ""),
                status=str(meta.get("status") or ""),
                cited=_texts(meta.get("cited")),
                judged=_texts(meta.get("judged")),
                pages=tuple(_texts(p) for p in cast(list[object], pages))
                if isinstance(pages, list)
                else (),
                unread=_texts(meta.get("unread")),
                selected=_texts(meta.get("selected")),
                parent=str(meta.get("parent") or ""),
                tail=_texts(meta.get("tail")),
                selectors=_texts(meta.get("selectors")),
            )
        )
    return held
