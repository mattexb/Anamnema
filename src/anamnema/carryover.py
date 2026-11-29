"""Which held briefings a compaction brings back loaded, and which wait for their subject.

Ported from the source project (7b8d1c9, alignment feature 12, 2026-11-28): ``carryover.py`` and the
carry-over part of ``hooks.py`` (``_leave_unread``, ``_reached``, ``unread_line``,
``reached_line``). Reading every briefing again after a compaction, whatever the work was,
cost 37,000 tokens in one measured case. Only the briefings on the subject of the
last message come back loaded; each other one stays held as a title line, and is asked for by
name when a later message reaches its subject: by meaning, by words found only in it, or by a
note it cites coming back. Without a subject to compare, or when the encoder does not answer,
every briefing comes back.

A compaction took Anamnema's acknowledged briefing reads out of the context and nothing asked for
them again; the first prompt after it now does, through the stack's own ``deliver``. It runs on
UserPromptSubmit, where no other handler takes the continuity lock.
"""

import re
from collections.abc import Callable, Sequence
from importlib.resources import files
from pathlib import Path
from typing import Annotated

from pydantic import Field, ValidationError

from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_policy import briefing_policy
from anamnema.briefing_stack import BriefStack, stack_policy
from anamnema.continuity import Continuity
from anamnema.continuity_config import continuity_config, continuity_policy
from anamnema.delivery_log import BRIEFING_CHANNEL, record_delivery
from anamnema.hook_session import cosine, load_session, record_session
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.subject_log import Held, held_in

Vector = Sequence[float]
Embed = Callable[[list[str]], list[list[float]]]
WORD = re.compile(r"[a-z][a-z0-9-]{3,}")
CITATION = re.compile(r"\[[^\]]*\]")


class CarryPolicy(StrictModel):
    """the source project's ``carry_similarity``, ``carry_words``, ``unread_line`` and ``reached_line``."""

    carry_similarity: Annotated[float, Field(ge=-1, le=1)]
    carry_words: Annotated[int, Field(gt=0)]
    unread_line: Nonempty
    reached_line: Nonempty


def carry_policy(path: Path | None = None) -> CarryPolicy:
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/carryover.json").read_text(encoding="utf-8")
        )
        return CarryPolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid carry-over policy ({type(exc).__name__})") from exc


def split_held(
    holding: Sequence[Held], subject: Vector, vectors: list[list[float]], floor: float
) -> tuple[list[str], dict[str, list[float]]]:
    """The briefings left unread after a compaction, and each one's question vector. The closest
    to ``subject`` is always loaded, with any other at least ``floor`` close to it."""
    if len(holding) < 2 or not subject:
        return [], {}
    by_name = dict(zip((e.name for e in holding), vectors, strict=True))
    scores = {name: cosine(vector, subject) for name, vector in by_name.items()}
    closest = max(scores, key=lambda name: scores[name])
    unread = [n for n, score in scores.items() if n != closest and score < floor]
    return unread, {name: by_name[name] for name in unread}


def reached(vectors: dict[str, list[float]], message: Vector, floor: float) -> list[str]:
    """The unread briefings a message has reached: at least ``floor`` close to its question."""
    return [name for name, vector in vectors.items() if cosine(vector, message) >= floor]


def notes_of(entry: Held) -> set[str]:
    """Every note a briefing cites, its further pages included."""
    return set(entry.cited) | {note for ids in entry.pages for note in ids}


def _words(text: str) -> set[str]:
    return set(WORD.findall(text.lower()))


def named_in(text: str, bodies: dict[str, str], unread: list[str], count: int) -> list[str]:
    """The unread briefings ``text`` names: it holds ``count`` words found in that briefing and
    in no other held one; a subject is often named in words its question does not use."""
    bags = {name: _words(CITATION.sub(" ", body)) for name, body in bodies.items()}
    asked = _words(text)
    found: list[str] = []
    for name in unread:
        others = set[str]().union(*(bag for other, bag in bags.items() if other != name))
        if len((bags.get(name, set[str]()) - others) & asked) >= count:
            found.append(name)
    return found


class Carry:
    """One session's carry-over: the stack its briefings are held in and how to embed."""

    def __init__(
        self, roots: tuple[Path, Path, Path], instance: str, session: str, embed: Embed
    ) -> None:
        briefing_root, stack_root, continuity = roots
        config = continuity_config(continuity)
        if config.instance != instance:
            raise SetupError("carry-over assistant differs from the continuity deployment")
        self.files = BriefFiles(briefing_root, brief_file_policy())
        self.stack_root, self.instance, self.session = stack_root, instance, session
        self.stack = BriefStack(
            stack_root,
            self.files,
            Continuity(config, continuity_policy()),
            briefing_policy(),
            stack_policy(),
        )
        self.embed, self.policy = embed, carry_policy()
        # The hook state file, so each briefing read again is a delivery-log row.
        self.path: Path | None = None

    def held(self) -> list[Held]:
        return held_in(self.stack_root, stack_policy(), self.files, self.instance, self.session)

    def body(self, name: str) -> str:
        _, pages = self.files.read(self.instance, name)
        return " ".join(page.read_text(encoding="utf-8") for page in pages)

    def deliver(self, entries: list[Held], line: str) -> list[str]:
        """Each briefing read again as a new required read, with its line before it."""
        said: list[str] = []
        for entry in entries:
            read = self.stack.deliver(self.session, entry.name)
            if self.path is not None:
                state = load_session(self.path)
                turn = (state.messages, state.windows)
                record_delivery(
                    self.path, BRIEFING_CHANNEL, turn, list(entry.cited), briefing=entry.name
                )
            said += [line.format(name=entry.name, question=entry.question), read["required_read"]]
        return said

    def after_compaction(self, path: Path) -> list[str]:
        """At the first prompt after a compaction: load the briefings on the last subject, and
        leave each other one held as a title line. Every one is loaded when there is no subject
        to compare or the encoder does not answer."""
        state = load_session(path)
        holding = self.held()
        unread: list[str] = []
        vectors: dict[str, list[float]] = {}
        if len(holding) > 1 and state.carry_vector:
            try:
                questions = self.embed([e.question or e.name for e in holding])
                unread, vectors = split_held(
                    holding, state.carry_vector, questions, self.policy.carry_similarity
                )
            except SetupError, OSError, ValueError:
                unread, vectors = [], {}
        loaded = [e for e in holding if e.name not in unread]
        record_session(
            path,
            (),
            0,
            carry_pending=False,
            carry_vector=(),
            unread=tuple(unread),
            unread_vectors={n: tuple(v) for n, v in vectors.items()},
        )
        lines = [
            self.policy.unread_line.format(name=e.name, question=e.question)
            for e in holding
            if e.name in unread
        ]
        loaded_line = "Briefing {name} ({question}) came back after the compaction: read it."
        return [*self.deliver(loaded, loaded_line), *lines]

    def reached_now(self, path: Path, text: str, brought: set[str]) -> list[str]:
        """The unread briefings this message reaches, read now."""
        state = load_session(path)
        if not state.unread:
            return []
        holding = {e.name: e for e in self.held()}
        waiting = [name for name in state.unread if name in holding]
        bodies = {name: self.body(name) for name in holding}
        names = named_in(text, bodies, waiting, self.policy.carry_words)
        if state.last_vector:
            vectors = {n: list(v) for n, v in state.unread_vectors.items() if n in waiting}
            names += reached(vectors, state.last_vector, self.policy.carry_similarity)
        names += [n for n in waiting if brought & notes_of(holding[n])]
        found = [holding[name] for name in dict.fromkeys(names)]
        if not found:
            return []
        left = tuple(name for name in state.unread if name not in names)
        record_session(path, (), 0, unread=left)
        return self.deliver(found, self.policy.reached_line)


def carry_context(path: Path, carry: Carry | None, text: str, brought: set[str]) -> str:
    """The carry-over part of a prompt's context; nothing without a carry deployment."""
    if carry is None:
        return ""
    carry.path = path
    state = load_session(path)
    parts: list[str] = []
    if state.carry_pending:
        parts += carry.after_compaction(path)
    parts += carry.reached_now(path, text, brought)
    return "\n\n".join(parts)
