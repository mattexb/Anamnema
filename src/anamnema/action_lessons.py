"""Lessons that fit an action, chosen by fit rather than by a fixed count.

Three roads, as in lessons near the action in meaning; lessons linked to the activity concepts the
action reaches by its words, the file it edits and the shell operators it uses (``concepts``,
``action_targets``); and lessons whose proven match rule fits the action (``lesson_rules``), which
come every time, outside the condition check, with the routes whose rules fit.

Every owned lesson whose passage is near the action text and that is admitted for delivery
comes back, nearest first. There is no cap on how many fit: a fixed count of two had
dropped lessons that applied (lesson-delivery fix, 2026-11-27). The candidate bound only
limits the vector search; the hook's byte budget bounds what reaches the session.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, cast

from pydantic import Field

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
from anamnema.entity_link_graph import EntityLinkGraph
from anamnema.entity_link_policy import entity_link_policy
from anamnema.graph_store import GraphStore
from anamnema.lesson_graph import LessonGraph, LessonPending
from anamnema.lesson_models import REVIEWED
from anamnema.lesson_policy import LessonPolicy
from anamnema.lesson_read import LessonReader
from anamnema.lesson_roads import LessonRoads, in_turns_of
from anamnema.lesson_rules import fitting
from anamnema.lesson_search import LessonSearch
from anamnema.memory_models import MemoryInputError
from anamnema.mention_cards import mentioned
from anamnema.search_services import CPUEncoder
from anamnema.setup_config import StrictModel, load_policy


class ActionPolicy(StrictModel):
    """How far the search looks and how near a lesson must be to fit."""

    candidates: Annotated[int, Field(gt=0)]
    min_similarity: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    max_action_characters: Annotated[int, Field(gt=0)]
    # The concept road: the nearest lessons of the reached concepts, and how many of them come
    # when no condition check judges them.
    concept_candidates: Annotated[int, Field(gt=0)]
    unchecked_concept_lessons: Annotated[int, Field(ge=0)]
    # Whether lessons near the action by meaning alone come too, beside the concept road. Off,
    # only the lessons of the concepts the action reaches are candidates: near by meaning alone,
    # unrelated lessons of high severity took the places (measured on replayed actions).
    # Optional, so an operator file written before it still loads.
    near_road: bool = True
    # The concept road ranked as a measured hook does: the concepts take turns for the nearest
    # candidates, and without a condition check the admitted ones come by severity, then real
    # events, then nearness, the concepts again in turns. Off, the nearest come first.
    concept_turns: bool = False
    # The concept road's nearness from the action in words (its description, or this many first
    # characters of its command, with operation, head, repository and file name), not from the
    # whole action text with the code it writes. 0 keeps the whole action text.
    query_characters: Annotated[int, Field(ge=0)] = 0


def action_policy(path: Path | None = None) -> ActionPolicy:
    """Read the packaged policy or an explicit replacement."""
    return load_policy(
        ActionPolicy, "action_lessons.json", path, "invalid action lesson policy ({kind})"
    )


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

        ``road`` is the session's say on the concept road: whether this target and operation is new
        in the context window, and the concepts whose budget is spent. ``fired`` names the
        unconfirmed proposals the action reached, recorded for their review; ``advised`` the
        concepts whose lessons came, for the session to count.
        """
        if not action.strip() or len(action) > self.policy.max_action_characters:
            raise MemoryInputError("action violates configured lesson limit")
        vector = None
        # A target already met in this context window brings only its rule lessons.
        near = []
        if road[0] and self.policy.near_road:
            vector = self.encoder.encode([action], passage=False)[0]
            near = LessonSearch(self.store).scored(instance, vector, self.policy.candidates)
        found = self._admitted_near(instance, near, cwd)
        target = target_of(tool, tool_input or {}, cwd) if tool else None
        fired: list[str] = []
        reached: list[str] = []
        if tool and target is not None and road[0]:

            def near_vector() -> tuple[float, ...]:
                if not self.policy.query_characters and vector is not None:
                    return vector
                query = (
                    target.query(self.policy.query_characters)
                    if self.policy.query_characters
                    else action
                )
                return self.encoder.encode([query], passage=False)[0]

            concept_lessons, fired, reached = self._by_concepts(
                instance, (tool, target, cwd), near_vector, {f["id"] for f in found}, road[1]
            )
            found += concept_lessons
        found = self._holding(action, cwd, found)
        always = self._by_rules(instance, tool, target, cwd) if tool and target else []
        # Every concept reached counts once when its advice came.
        advised = reached if any(item.get("via") for item in found) else []
        self._exceptions(instance, action, found + always)
        return {"lessons": found, "always": always, "fired": fired, "advised": advised}

    def _exceptions(self, instance: str, action: str, items: list[dict[str, Any]]) -> None:
        """Beside each lesson, the notes on the cards of the entities this action names that are
        that lesson's exception for them (``entities --link --exception-to``); a lesson delivered
        for any other entity comes unchanged."""
        if not items:
            return
        s = self.store.settings
        rows = self.store.read(
            f"MATCH (n:{s.note_label} {{instance:$instance}})-[r:ABOUT_ENTITY]->"
            f"(e:{s.entity_label} {{instance:$instance}}) "
            "WHERE r.exception_to IN $ids AND e.status<>'dropped' AND n.status='active' "
            "AND NOT coalesce(n.wrong_open,false) "
            "RETURN r.exception_to AS lesson,e.name AS name,e.aliases AS aliases,"
            "e.status AS status,e.type AS type,n.note_id AS note,n.text AS text "
            "ORDER BY e.name,n.note_id",
            instance=instance,
            ids=[str(item["id"]) for item in items],
        )
        if not rows:
            return
        # Which entity the action names is read against every live entity, as a card mention
        # is: a name two entities share names neither, and only the entity named for sure
        # brings its exceptions.
        policy = entity_link_policy()
        roster = [
            entity.model_dump() for entity in EntityLinkGraph(self.store, policy).roster(instance)
        ]
        named = set(mentioned(action, roster, frozenset(policy.uncarded_types))[0])
        for item in items:
            told = [
                {"entity": row["name"], "note": row["note"], "text": row["text"]}
                for row in rows
                if row["lesson"] == item["id"] and row["name"] in named
            ]
            if told:
                item["exceptions"] = told

    def _ranked(self, found: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """By severity in the configured order, then real events, then nearness, then id; the
        concepts in turns."""
        severities = list(self.reader.policy.severities)

        def rank(item: dict[str, Any]) -> tuple[int, int, float, str]:
            severity = str(item.get("severity"))
            place = severities.index(severity) if severity in severities else len(severities)
            return (place, -int(item.get("events", 0)), -float(item["similarity"]), str(item["id"]))

        ordered = sorted(found, key=rank)
        home = {str(item["id"]): (item["via"] or [""])[0] for item in ordered}
        by_id = {str(item["id"]): item for item in ordered}
        return [by_id[i] for i in in_turns_of([str(item["id"]) for item in ordered], home)]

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
        vector: Callable[[], tuple[float, ...]],
        known: set[str],
        spent: frozenset[str],
    ) -> tuple[list[dict[str, Any]], list[str], list[str]]:
        """The admitted lessons of the activity concepts this action reaches, nearest first,
        the unconfirmed proposals it fired and the confirmed concepts it reached.

        A scratch file is not the work, and the review of the concepts names their aliases in
        its own arguments: neither reaches a concept. A proposal brings nothing until
        a review confirms it; the action that reached it is recorded for that review. Without a
        condition check only ``unchecked_concept_lessons`` come, so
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
        found = self._concept_lessons(instance, reached, vector(), cwd, known) if reached else []
        if self.check is None:
            found = self._unchecked(found)
        return found, unconfirmed, sorted(reached)

    def named(
        self, instance: str, text: str, cwd: str | None, met: frozenset[str]
    ) -> dict[str, Any]:
        """The lessons of the activities a tool's failure names that the session has not met.

        A failure names its subject in words, not in the action that ran: the concept list's
        aliases are looked for in the failure's text, nearness is measured from it, and the
        session's met concepts are passed over. Never checked by the condition check, so capped as
        ``unchecked_concept_lessons``. ``named`` is every concept the text named, for the session
        to count as met; ``advised`` the ones whose lessons came.
        """
        if not text.strip() or len(text) > self.policy.max_action_characters:
            raise MemoryInputError("failure text violates configured lesson limit")
        vocabulary = self.concepts.vocabulary(instance, self.vocabulary)
        named = vocabulary.named_in(text.lower()) - met
        confirmed = {c for c in named if vocabulary.concepts[c].status != UNCONFIRMED}
        vector = self.encoder.encode([text], passage=False)[0]
        found = self._unchecked(self._concept_lessons(instance, confirmed, vector, cwd, set()))
        advised = sorted(confirmed) if found else []
        return {"lessons": found, "always": [], "named": sorted(named), "advised": advised}

    def _concept_lessons(
        self,
        instance: str,
        reached: set[str],
        vector: tuple[float, ...],
        cwd: str | None,
        known: set[str],
    ) -> list[dict[str, Any]]:
        """The admitted lessons of these concepts nearest the vector, each with the concepts it
        came by and its real events."""
        found: list[dict[str, Any]] = []
        nearest = self.roads.by_concepts(
            instance, reached, vector, self.policy.concept_candidates, self.policy.concept_turns
        )
        for identity, score in nearest:
            if identity in known:
                continue
            try:
                lesson = self.reader.read(instance, identity, cwd=cwd)
            except LessonPending:
                continue
            if lesson["admitted"]:
                via = sorted(reached & set(lesson.get("concepts") or []))
                counts = cast(dict[str, int], lesson.get("events") or {})
                events = int(counts.get("events", 0))
                found.append({**_shown(lesson, score), "via": via, "events": events})
        return found

    def _unchecked(self, found: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Without a condition check, only the first few, ranked when the policy says so."""
        if self.policy.concept_turns:
            found = self._ranked(found)
        return found[: self.policy.unchecked_concept_lessons]

    def _by_rules(
        self, instance: str, tool: str, target: Any, cwd: str | None
    ) -> list[dict[str, Any]]:
        """The lessons whose proven match rule fits, with the routes whose rules fit.

        Outside admission and the condition check: a rule says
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
                # a wrong lesson misleads action.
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
