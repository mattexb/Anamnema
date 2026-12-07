"""Lessons that fit an action, chosen by fit rather than by a fixed count.

Three roads, as in the source project (alignment feature 4, 2026-11-28): lessons near the action in
meaning; lessons linked to the activity concepts the action reaches by its words, the file it
edits and the shell operators it uses (``concepts``, ``action_targets``); and lessons whose
proven match rule fits the action (``lesson_rules``), which come every time, outside the
condition check, with the routes whose rules fit.

Every owned lesson whose passage is near the action text and that is admitted for delivery
comes back, nearest first. There is no cap on how many fit: a fixed count of two had
dropped lessons that applied (lesson-delivery fix, 2026-11-27). The candidate bound only
limits the vector search; the hook's byte budget bounds what reaches the session.
"""

from importlib.resources import files
from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, ValidationError

from anamnema.action_targets import SCRATCH_PREFIXES, plain_words, target_of
from anamnema.concept_store import ConceptStore
from anamnema.concepts import (
    UNCONFIRMED,
    Vocabulary,
    command_heads,
    command_operators,
    load_vocabulary,
)
from anamnema.condition_judge import ConditionCheck
from anamnema.graph_store import GraphStore
from anamnema.lesson_graph import LessonGraph, LessonPending
from anamnema.lesson_models import REVIEWED
from anamnema.lesson_policy import LessonPolicy
from anamnema.lesson_read import LessonReader
from anamnema.lesson_roads import LessonRoads
from anamnema.lesson_rules import fitting
from anamnema.lesson_search import LessonSearch
from anamnema.memory_models import MemoryInputError
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import SetupError, StrictModel


class ActionPolicy(StrictModel):
    """How far the search looks and how near a lesson must be to fit."""

    candidates: Annotated[int, Field(gt=0)]
    min_similarity: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    max_action_characters: Annotated[int, Field(gt=0)]
    # The concept road: the nearest lessons of the reached concepts, and how many of them come
    # when no condition check judges them (the source project: nearest 8, then action_notes 2).
    concept_candidates: Annotated[int, Field(gt=0)]
    unchecked_concept_lessons: Annotated[int, Field(ge=0)]


def action_policy(path: Path | None = None) -> ActionPolicy:
    """Read the packaged policy or an explicit replacement."""
    try:
        raw = (
            path.read_text(encoding="utf-8")
            if path
            else files("anamnema").joinpath("config/action_lessons.json").read_text("utf-8")
        )
        return ActionPolicy.model_validate_json(raw)
    except (OSError, UnicodeError, ValidationError) as exc:
        raise SetupError(f"invalid action lesson policy ({type(exc).__name__})") from exc


class ActionLessons:
    """Owned, admitted, current lessons near one action; nothing is written."""

    def __init__(
        self,
        store: GraphStore,
        encoder: CPUEncoder,
        lessons: LessonPolicy,
        policy: ActionPolicy | None = None,
        check: ConditionCheck | None = None,
        vocabulary: Vocabulary | None = None,
    ) -> None:
        self.store, self.encoder = store, encoder
        self.vocabulary = vocabulary or load_vocabulary()
        self.roads = LessonRoads(store)
        self.concepts = ConceptStore(store)
        self.reader = LessonReader(LessonGraph(store), lessons)
        self.policy = policy or action_policy()
        self.check = check

    def fitting(
        self,
        instance: str,
        action: str,
        cwd: str | None = None,
        tool: str | None = None,
        tool_input: dict[str, Any] | None = None,
        road: tuple[bool, frozenset[str]] = (True, frozenset()),
    ) -> dict[str, Any]:
        """Each fitting lesson with its similarity, statement and routes, nearest first.

        With the tool and its input, the lessons of the concepts the action reaches join the
        near ones, and the lessons whose proven match rule fits come in ``always``. With a
        condition check, only the lessons with a route whose condition holds come, each with
        those routes only; ``always`` is not checked.

        ``road`` is the session's say on the concept road (the source project ``components`` and
        ``action_concept_budget``): whether this target and operation is new in the context
        window, and the concepts whose budget is spent. ``fired`` names the unconfirmed
        proposals the action reached, recorded for their review; ``advised`` the concepts whose
        lessons came, for the session to count.
        """
        if not action.strip() or len(action) > self.policy.max_action_characters:
            raise MemoryInputError("action violates configured lesson limit")
        vector = self.encoder.encode([action], passage=False)[0]
        # A target already met in this context window brings only its rule lessons (the source project:
        # a met target returns before _advice).
        near = (
            LessonSearch(self.store).scored(instance, vector, self.policy.candidates)
            if road[0]
            else []
        )
        found = self._admitted_near(instance, near, cwd)
        target = target_of(tool, tool_input or {}, cwd) if tool else None
        fired: list[str] = []
        reached: list[str] = []
        if tool and target is not None and road[0]:
            concept_lessons, fired, reached = self._by_concepts(
                instance, (tool, target, cwd), vector, {f["id"] for f in found}, road[1]
            )
            found += concept_lessons
        found = self._holding(action, cwd, found)
        always = self._by_rules(instance, tool, target, cwd) if tool and target else []
        # Every concept reached counts once when its advice came (the source project ``advised``).
        advised = reached if any(item.get("via") for item in found) else []
        return {"lessons": found, "always": always, "fired": fired, "advised": advised}

    def _admitted_near(
        self, instance: str, near: list[tuple[str, float]], cwd: str | None
    ) -> list[dict[str, Any]]:
        """The admitted lessons among the near ones that reach the minimum similarity."""
        found: list[dict[str, Any]] = []
        for identity, score in near:
            if score < self.policy.min_similarity:
                continue
            try:
                lesson = self.reader.read(instance, identity, cwd=cwd)
            except LessonPending:
                continue
            if lesson["admitted"]:
                found.append(_shown(lesson, score))
        return found

    def _holding(
        self, action: str, cwd: str | None, found: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """The lessons with a route whose condition holds, each with those routes only."""
        if self.check is None or not found:
            return found
        holds = self.check.holding(action, cwd, found)
        return [
            {**item, "routes": [item["routes"][i] for i in holds[item["id"]]]}
            for item in found
            if item["id"] in holds
        ]

    def _by_concepts(
        self,
        instance: str,
        action: tuple[str, Any, str | None],
        vector: tuple[float, ...],
        known: set[str],
        spent: frozenset[str],
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        """The admitted lessons of the activity concepts this action reaches, nearest first,
        the unconfirmed proposals it fired and the confirmed concepts it reached.

        A scratch file is not the work, and the review of the concepts names their aliases in
        its own arguments: neither reaches a concept (the source project). A proposal brings nothing until
        a review confirms it; the action that reached it is recorded for that review (the source project
        0.8.4 noise fix). Without a condition check only ``unchecked_concept_lessons`` come, so
        a broad concept never floods an action.
        """
        tool, target, cwd = action
        if target.file.startswith(SCRATCH_PREFIXES) or is_concept_review(target.command):
            return [], [], []
        vocabulary = self.concepts.vocabulary(instance, self.vocabulary)
        operators = command_operators(target.command) if tool == "Bash" else frozenset[str]()
        heads = command_heads(target.command) if tool == "Bash" else frozenset[str]()
        reached = vocabulary.of_action(tool, plain_words(target), target.file, operators, heads)
        reached -= spent
        unconfirmed = sorted(c for c in reached if vocabulary.concepts[c].status == UNCONFIRMED)
        if unconfirmed:
            done = f"{tool}: {target.description or target.command or target.file}"
            self.concepts.fired(instance, unconfirmed, done)
        reached -= set(unconfirmed)
        found: list[dict[str, Any]] = []
        nearest = self.roads.by_concepts(instance, reached, vector, self.policy.concept_candidates)
        for identity, score in nearest:
            if identity in known:
                continue
            try:
                lesson = self.reader.read(instance, identity, cwd=cwd)
            except LessonPending:
                continue
            if lesson["admitted"]:
                via = sorted(reached & set(lesson.get("concepts") or []))
                found.append({**_shown(lesson, score), "via": via})
        if self.check is None:
            found = found[: self.policy.unchecked_concept_lessons]
        return found, unconfirmed, sorted(reached)

    def _by_rules(
        self, instance: str, tool: str, target: Any, cwd: str | None
    ) -> list[dict[str, Any]]:
        """The lessons whose proven match rule fits, with the routes whose rules fit.

        Outside admission and the condition check, as the source project' rule path (M4): a rule says
        the lesson fits, so it comes whenever its action comes.
        """
        fits = fitting(self.roads.rule_lessons(instance), tool, target)
        shown: list[dict[str, Any]] = []
        for identity in sorted(fits):
            try:
                lesson = self.reader.read(instance, identity, cwd=cwd)
            except LessonPending:
                continue
            if lesson.get("status") != REVIEWED:
                # A lesson in conflict waits for the review stop and a retired one never comes:
                # a wrong lesson misleads action (Matteo, 2026-12-04; the source project 0.14.0).
                continue
            item = _shown(lesson, 1.0)
            item["routes"] = [r for i, r in enumerate(item["routes"]) if i in fits[identity]]
            shown.append(item)
        return shown


def _shown(lesson: dict[str, Any], score: float) -> dict[str, Any]:
    return {
        "id": lesson["lesson_id"],
        "similarity": score,
        "statement": lesson["statement"],
        "severity": lesson["severity"],
        "scope": lesson.get("scope"),
        "applies_to": lesson.get("applies_to"),
        "wrong_reason": lesson.get("wrong_reason"),
        "routes": [
            {
                "condition": route["condition"],
                "correction": route["correction"],
                "exception": route["exception"],
            }
            for route in lesson["routes"]
        ],
    }


REVIEW_COMMAND = ("anamnema", "concept")


def is_concept_review(command: str | None) -> bool:
    """Whether a command is the review of the concepts themselves: it names
    their aliases in its arguments, so it is never an activity."""
    words = (command or "").split()
    return (
        len(words) >= len(REVIEW_COMMAND)
        and (
            Path(words[0]).name,
            *words[1 : len(REVIEW_COMMAND)],
        )
        == REVIEW_COMMAND
    )
