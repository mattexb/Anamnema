"""Activity concepts: the activities a lesson applies to, the bridge between an action and what
was learned.

Ported from the source project ``concepts.py`` (7b8d1c9, alignment feature 4, 2026-11-28). A small, versioned
vocabulary of activity concepts; an action reaches
concepts by exact words, by the file it edits and by the shell operators it really uses, never by
a model call. Measured in the source project on recorded actions: calibration 6 of 7, held-out 9 of 10,
fresh 5 of 5; meaning search alone had found 3 of 7.

The vocabulary is the operator's (``config/concepts.json``): each concept's definition is the
lesson writer's concept list (``lessons.json`` ``concepts``) and its recognition is here, so one
name means one activity in both. A concept the memory proposes is ``unconfirmed`` until a review
confirms it; its aliases match only as whole words.
"""

import functools
import json
import re
import shlex
from collections.abc import Callable
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Any, cast

from anamnema.setup_config import SetupError

WRITE_TOOLS = frozenset({"Edit", "Write", "NotebookEdit"})
CONFIRMED = "confirmed"
UNCONFIRMED = "unconfirmed"
LIST_ORIGIN = "list"
MEMORY_ORIGIN = "memory"
# Shell control operators a concept can be recognised by, read from a parsed command.
SHELL_OPERATORS = frozenset({"|", "||", "&&", ";", "|&", "&"})
# An unconfirmed concept's one-word alias fires only as the command run, never inside its
# arguments; the words that run another command after them.
PLAIN_WORD = re.compile(r"[^\W\d_]+")
COMMAND_PREFIXES = frozenset({"sudo", "env", "nohup", "time", "exec"})
CONCEPT_ID = re.compile(r"[a-z][a-z0-9-]{2,39}")


@dataclass(frozen=True)
class Concept:
    """One activity: what it is, the words that name it, the files whose editing is it, and the
    shell control operators whose use is it.
    """

    id: str
    definition: str
    aliases: tuple[str, ...]
    write_suffixes: tuple[str, ...] = ()
    operators: tuple[str, ...] = ()
    status: str = CONFIRMED
    origin: str = LIST_ORIGIN

    def names(self, words: str, heads: frozenset[str] | None = None) -> bool:
        """Whether an alias appears in these lowercase words. A proposed concept's alias must
        stand as a whole word or phrase (a short alias matched as a substring reaches almost every
        action); the hand-written list keeps its measured substring match.
        """
        if self.origin == LIST_ORIGIN:
            return any(alias in words for alias in self.aliases)
        return any(self._names_one(alias, words, heads) for alias in self.aliases if alias.strip())

    def _names_one(self, alias: str, words: str, heads: frozenset[str] | None) -> bool:
        """One alias; an unconfirmed one-word alias counts only as the command run (``heads``)."""
        if heads is not None and self.status == UNCONFIRMED and PLAIN_WORD.fullmatch(alias):
            return alias in heads
        return whole(alias).search(words) is not None


@dataclass(frozen=True)
class Vocabulary:
    """The versioned concept list."""

    version: str
    concepts: dict[str, Concept]

    def named_in(self, words: str, heads: frozenset[str] | None = None) -> set[str]:
        """Concepts whose aliases appear in these words (already lowercase)."""
        return {c.id for c in self.concepts.values() if c.names(words, heads)}

    def of_action(
        self,
        tool: str,
        words: str,
        file: str,
        operators: frozenset[str] = frozenset(),
        heads: frozenset[str] | None = None,
    ) -> set[str]:
        """Concepts an action reaches: its words, editing a file a concept is about, and the
        shell control operators its command really uses (parsed, never a quoted ``|``).
        """
        found = self.named_in(words, heads)
        if tool in WRITE_TOOLS and file:
            found |= {
                c.id
                for c in self.concepts.values()
                if c.write_suffixes and file.endswith(c.write_suffixes)
            }
        if operators:
            found |= {c.id for c in self.concepts.values() if set(c.operators) & operators}
        return found

    def with_proposed(self, proposed: list[Concept]) -> Vocabulary:
        """The list with the memory's proposed concepts added; a hand-written id always wins."""
        extra = {c.id: c for c in proposed if c.id not in self.concepts}
        return Vocabulary(self.version, {**self.concepts, **extra})


Reach = Callable[[Vocabulary, dict[str, Any]], set[str]]


def _identity_problems(vocabulary: Vocabulary, concept: Concept) -> list[str]:
    """A proposed concept needs a new slug id, a definition and a way to be recognised."""
    problems: list[str] = []
    if not CONCEPT_ID.fullmatch(concept.id):
        problems.append(f"id {concept.id!r} is not a short lowercase slug")
    if concept.id in vocabulary.concepts:
        problems.append(f"id {concept.id!r} already exists")
    if not concept.definition.strip():
        problems.append("no definition")
    if not (concept.aliases or concept.write_suffixes or concept.operators):
        problems.append("no way to recognise the action")
    return problems


def _alias_problems(
    vocabulary: Vocabulary, concept: Concept, alias_min_characters: int
) -> list[str]:
    """Aliases must be long enough and must not overlap another concept's alias."""
    problems: list[str] = []
    taken = {a: c.id for c in vocabulary.concepts.values() for a in c.aliases}
    for alias in concept.aliases:
        # An empty alias fired on unrelated actions.
        if not alias.strip():
            problems.append("an empty alias")
        if len(alias) < alias_min_characters:
            problems.append(f"alias {alias!r} shorter than {alias_min_characters} characters")
        for other, owner in taken.items():
            if whole(other).search(alias) or whole(alias).search(other):
                problems.append(f"alias {alias!r} overlaps {owner}'s {other!r}")
    return problems


def _vocabulary_problems(concept: Concept) -> list[str]:
    """Only real shell control operators and file types written as suffixes."""
    problems: list[str] = []
    unknown = set(concept.operators) - SHELL_OPERATORS
    if unknown:
        problems.append(f"not shell control operators: {sorted(unknown)}")
    if any(not s.startswith(".") or len(s) < 2 for s in concept.write_suffixes):
        problems.append("a file type is not a suffix like .py")
    return problems


def guard(
    vocabulary: Vocabulary,
    concept: Concept,
    fires_on: dict[str, Any],
    not_on: dict[str, Any],
    reach: Reach,
    alias_min_characters: int,
) -> list[str]:
    """Why a proposed concept may not go live, or nothing (a deterministic activation guard).
    A new id with a definition and at least one way to be recognised; aliases
    long enough and not overlapping another concept's; only real shell operators and file types;
    and its own example action must reach it while its counter-example must not.
    """
    problems = [
        *_identity_problems(vocabulary, concept),
        *_alias_problems(vocabulary, concept, alias_min_characters),
        *_vocabulary_problems(concept),
    ]
    if problems:
        return problems
    trial = vocabulary.with_proposed([concept])
    if concept.id not in reach(trial, fires_on):
        problems.append("its own example action does not reach it")
    if concept.id in reach(trial, not_on):
        problems.append("its counter-example action reaches it")
    return problems


@functools.cache
def whole(alias: str) -> re.Pattern[str]:
    """An alias as a whole word or phrase: no letter, digit, dash or underscore around it.

    Compiled once per process: ``re`` keeps 512 patterns and a vocabulary can carry more
    aliases, which were compiled again on every action.
    """
    return re.compile(rf"(?<![\w-]){re.escape(alias)}(?![\w-])")


def command_heads(command: str) -> frozenset[str]:
    """The commands a shell line runs, by name: ``/usr/bin/scp`` is ``scp``.

    Its first word and each word after a control operator, past ``sudo``, ``env`` and
    ``NAME=value`` settings.
    """
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return frozenset()
    heads: set[str] = set()
    starting = True
    for token in tokens:
        if token in SHELL_OPERATORS:
            starting = True
        elif starting and token not in COMMAND_PREFIXES and "=" not in token:
            heads.add(token.rsplit("/", 1)[-1].lower())
            starting = False
    return frozenset(heads)


def command_operators(command: str) -> frozenset[str]:
    """The shell control operators a command really uses: parsed with punctuation tokens, so a
    ``|`` inside quotes is part of an argument, not a pipe.
    """
    lexer = shlex.shlex(command, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    try:
        tokens = list(lexer)
    except ValueError:
        return frozenset()
    return frozenset(token for token in tokens if token in SHELL_OPERATORS)


def _strings(value: object) -> tuple[str, ...]:
    items = cast(list[object], value) if isinstance(value, list) else []
    return tuple(str(item) for item in items)


def load_vocabulary(path: Path | None = None) -> Vocabulary:
    """The vocabulary file: an explicit path, or the packaged generic list."""
    try:
        text = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/concepts.json").read_text(encoding="utf-8")
        )
        raw = cast(dict[str, Any], json.loads(text))
        items = cast(dict[str, dict[str, Any]], raw["concepts"])
        concepts = {
            name: Concept(
                id=name,
                definition=str(item["definition"]),
                aliases=tuple(a.lower() for a in _strings(item.get("aliases"))),
                write_suffixes=_strings(item.get("write_suffixes")),
                operators=_strings(item.get("operators")),
            )
            for name, item in items.items()
        }
        return Vocabulary(version=str(raw["version"]), concepts=concepts)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise SetupError(f"concept vocabulary not readable ({type(exc).__name__})") from exc


def concept_of(row: dict[str, Any]) -> Concept:
    """A stored proposed concept as a Concept."""
    return Concept(
        id=str(row["name"]),
        definition=str(row.get("definition") or ""),
        aliases=tuple(a.lower() for a in _strings(row.get("aliases"))),
        write_suffixes=_strings(row.get("write_suffixes")),
        operators=_strings(row.get("operators")),
        status=str(row.get("status") or UNCONFIRMED),
        origin=MEMORY_ORIGIN,
    )
