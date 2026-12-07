"""Structured multi-lesson aggregation with strict label and source provenance."""

import re
from dataclasses import dataclass
from typing import Annotated, Any

from pydantic import JsonValue, ValidationError, WithJsonSchema, field_validator

from anamnema.action_targets import action_concepts
from anamnema.archive_models import canonical, digest
from anamnema.concepts import (
    MEMORY_ORIGIN,
    UNCONFIRMED,
    Concept,
    Vocabulary,
    guard,
    load_vocabulary,
)
from anamnema.lesson_models import LessonContent, LessonEpisode, LessonRoute, validate_support
from anamnema.lesson_policy import LessonPolicy
from anamnema.llama_provider import LlamaProvider
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.speech import scrub
from anamnema.speech_policy import SpeechPolicy, speech_policy

LABEL = re.compile(r"\b(?:n\d+|E\d+)\b")
NEW_LABEL = re.compile(r"L[1-9]\d*\Z", re.ASCII)
JUDGED_STATUSES = ("reviewed", "conflict")


class PlacedEpisode(StrictModel):
    """One note may join multiple lessons, or explicitly none."""

    lesson: Nonempty
    evidence: Nonempty
    event: Nonempty
    event_reason: str


class JudgedContent(LessonContent):
    """Conflicts are explicit, never guessed settled by parser fallback.

    A new lesson beside existing ones names the nearest (``nearest``, an E label) and writes how it
    differs from it (``differs``): one rule had splintered into fourteen lessons, each too weak to
    be delivered. Both fields are answer-only and never stored.
    """

    status: Annotated[Nonempty, WithJsonSchema({"type": "string", "enum": list(JUDGED_STATUSES)})]
    nearest: str = ""
    differs: str = ""

    @field_validator("status")
    @classmethod
    def known_status(cls, value: str) -> str:
        """Keep runtime validation consistent with the model-facing schema enum."""
        if value not in JUDGED_STATUSES:
            raise ValueError("lesson status must be reviewed or conflict")
        return value


class ProposedExample(StrictModel):
    """An action a proposed concept must reach, or must not: what the action hook reads."""

    tool: str = ""
    command: str = ""
    file: str = ""
    description: str = ""


class ProposedConcept(StrictModel):
    """An activity none of the listed concepts covers (the source project ``propose_instructions``)."""

    definition: str
    aliases: tuple[str, ...] = ()
    write_suffixes: tuple[str, ...] = ()
    operators: tuple[str, ...] = ()
    fires_on: ProposedExample
    not_on: ProposedExample


class LessonAnswer(StrictModel):
    """The source aggregator's complete labelled answer shape."""

    lessons: dict[str, JudgedContent]
    notes: dict[str, tuple[PlacedEpisode, ...]]
    proposed: dict[str, ProposedConcept] = {}


@dataclass(frozen=True)
class Proposal:
    """A proposed concept that passed its guard, with the examples it passed on."""

    concept: Concept
    fires_on: dict[str, str]
    not_on: dict[str, str]


def answer_schema(policy: LessonPolicy) -> dict[str, Any]:
    """Expose configured vocabulary constraints to generation as well as local validation."""
    schema = LessonAnswer.model_json_schema()
    # The writer chooses concepts from the list; proposing is the linker's (the source project).
    schema["properties"].pop("proposed", None)
    schema["$defs"]["PlacedEpisode"]["properties"]["evidence"]["enum"] = list(policy.evidence_types)
    schema["$defs"]["JudgedContent"]["properties"]["severity"]["enum"] = list(policy.severities)
    return schema


@dataclass(frozen=True)
class JudgedLesson:
    """Checked content ready for embedding and revision-guarded persistence."""

    id: str
    revision: int
    content: LessonContent
    episodes: tuple[LessonEpisode, ...]


@dataclass(frozen=True)
class Judgement:
    """One call's lessons, unresolved notes, and the proposals kept and rejected."""

    lessons: list[JudgedLesson]
    unresolved: list[str]
    proposals: list[Proposal]
    rejected: list[dict[str, Any]]


class LessonWriter:
    """No free-text JSON extraction, private CLI runner or unknown-label dropping."""

    def __init__(
        self,
        provider: LlamaProvider,
        policy: LessonPolicy,
        speech: SpeechPolicy | None = None,
        vocabulary: Vocabulary | None = None,
    ) -> None:
        self.provider, self.policy = provider, policy
        self.speech = speech or speech_policy()
        # The packaged activity list the guard checks a proposal against (concepts.json).
        self.vocabulary = vocabulary or load_vocabulary()
        self.identity = digest(
            {
                "model": provider.identity,
                "policy": policy.model_dump(mode="json"),
                "speech": self.speech.model_dump(mode="json"),
            }
        )

    def judge(
        self, instance: str, notes: list[dict[str, Any]], existing: list[dict[str, Any]]
    ) -> tuple[list[JudgedLesson], list[str]]:
        """Every note is addressed; unresolved is visible, never a guessed placement."""
        judged = self.judged(instance, notes, existing, [])
        return judged.lessons, judged.unresolved

    def judged(
        self,
        instance: str,
        notes: list[dict[str, Any]],
        existing: list[dict[str, Any]],
        live: list[Concept],
        closed: dict[str, str] | None = None,
    ) -> Judgement:
        """As ``judge``, with the memory's live proposals (``live``) offered beside the list;
        a merged name becomes its target and a dropped one is left off (``closed``)."""
        if not 1 <= len(notes) <= self.policy.batch or len(existing) > self.policy.candidates:
            raise SetupError("lesson generation input exceeds configured batch/candidate bound")
        offered = {
            **{c.id: f"{c.definition} (proposed, {c.status})" for c in live},
            **self.policy.concepts,
        }
        payload: dict[str, JsonValue] = {
            "concepts": dict(offered),
            "notes": [
                # Where a rule was said is its condition.
                {
                    "label": f"n{i}",
                    "text": note["text"],
                    "project": note.get("project") or "no project",
                    "source": note["source"],
                }
                for i, note in enumerate(notes, 1)
            ],
            "existing": [
                {
                    "label": f"E{i}",
                    **{
                        field: item.get(field)
                        for field in (
                            "statement",
                            "mechanism",
                            "routes",
                            "severity",
                            "status",
                            "conflict",
                            "concepts",
                        )
                    },
                }
                for i, item in enumerate(existing, 1)
            ],
        }
        body: dict[str, JsonValue] = {
            **self.policy.model_options,
            "model": str(self.provider.identity["alias"]),
            "stream": False,
            "max_tokens": self.policy.answer_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": self.policy.instructions
                    + "\n"
                    + scrub(canonical(payload).decode("utf-8"), self.speech)[0],
                }
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"schema": answer_schema(self.policy)},
            },
        }
        raw = self.provider.generate(body)
        try:
            answer = LessonAnswer.model_validate_json(raw)
        except ValidationError as exc:
            raise SetupError("lesson writer returned an invalid structured answer") from exc
        decided = closed or {}
        # Only the note-to-concept linker proposes a concept, as in the source project: it reads every
        # advice note, where the lesson writer sees one batch. A name the writer makes up is
        # refused, never stored.
        proposals: list[Proposal] = []
        rejected = [
            {"id": name, "problems": ["the lesson writer does not propose concepts"]}
            for name in answer.proposed
        ]
        allowed = set(offered)
        # A dropped name is left off; a merged one becomes the concept it was merged into.
        renamed = {n: into for n, into in decided.items() if into}
        refused = {str(r["id"]) for r in rejected} - set(renamed)
        refused |= {n for n, into in decided.items() if not into}
        try:
            lessons, unresolved = self._checked(
                instance,
                answer,
                notes,
                existing,
                digest(payload),
                (allowed | set(renamed.values()), refused, renamed),
            )
        except ValidationError as exc:
            raise SetupError("lesson writer returned an invalid structured answer") from exc
        return Judgement(lessons, unresolved, proposals, rejected)

    def _check_labels(
        self, answer: LessonAnswer, note_ids: dict[str, dict[str, Any]], old: dict[str, Any]
    ) -> None:
        """Refuse an answer whose notes, lesson count, labels or novelty claims do not hold."""
        if set(answer.notes) != set(note_ids):
            raise SetupError("lesson answer must address exactly the supplied note labels")
        if len(answer.lessons) > self.policy.max_lessons:
            raise SetupError("lesson answer exceeds configured lesson count")
        if any(label not in old and not NEW_LABEL.fullmatch(label) for label in answer.lessons):
            raise SetupError("lesson answer names an unknown lesson label")
        if old and any(
            label not in old and (content.nearest.strip() not in old or not content.differs.strip())
            for label, content in answer.lessons.items()
        ):
            raise SetupError(
                "a new lesson does not say how it differs from the nearest existing one"
            )

    def _episodes(
        self,
        answer: LessonAnswer,
        note_ids: dict[str, dict[str, Any]],
        ids: dict[str, str],
        call: str,
    ) -> dict[str, list[LessonEpisode]]:
        """The episodes each lesson label receives from the answer's placements."""
        episodes: dict[str, list[LessonEpisode]] = {label: [] for label in answer.lessons}
        for label, placements in answer.notes.items():
            if len({place.lesson for place in placements}) != len(placements):
                raise SetupError("lesson answer repeats a note's placement")
            for place in placements:
                if place.lesson not in episodes or place.evidence not in self.policy.evidence_types:
                    raise SetupError("lesson placement has unknown lesson or evidence type")
                episodes[place.lesson].append(
                    LessonEpisode(
                        note=ids[label],
                        evidence=place.evidence,
                        event=digest([call, place.event]),
                        event_reason=LABEL.sub(
                            lambda m: ids.get(m.group(), m.group()), place.event_reason
                        ),
                        records=tuple(note_ids[label]["source_ids"]),
                    )
                )
        return episodes

    def _checked(
        self,
        instance: str,
        answer: LessonAnswer,
        notes: list[dict[str, Any]],
        existing: list[dict[str, Any]],
        call: str,
        concepts: tuple[set[str], set[str], dict[str, str]],
    ) -> tuple[list[JudgedLesson], list[str]]:
        note_ids = {f"n{i}": note for i, note in enumerate(notes, 1)}
        old = {f"E{i}": item for i, item in enumerate(existing, 1)}
        self._check_labels(answer, note_ids, old)
        keys = {
            label: str(old[label]["lesson_id"])
            if label in old
            else digest([instance, self.identity, call, label])
            for label in answer.lessons
        }
        ids = {
            **{label: str(note["note"]) for label, note in note_ids.items()},
            **{label: str(item["lesson_id"]) for label, item in old.items()},
        }
        episodes = self._episodes(answer, note_ids, ids, call)
        allowed, refused, renamed = concepts
        result = [
            self._lesson(
                # A concept whose proposal failed its guard is left off the lesson, as the source project
                # keeps only known concepts. Any other unknown name rejects the answer.
                content.model_copy(
                    update={
                        "concepts": tuple(
                            dict.fromkeys(
                                renamed.get(c, c) for c in content.concepts if c not in refused
                            )
                        )
                    }
                ),
                keys[label],
                old.get(label),
                episodes[label],
                (ids, allowed),
            )
            for label, content in answer.lessons.items()
        ]
        return result, [ids[label] for label, placements in answer.notes.items() if not placements]

    def _lesson(
        self,
        content: JudgedContent,
        key: str,
        previous: dict[str, Any] | None,
        episodes: list[LessonEpisode],
        labels: tuple[dict[str, str], set[str]],
    ) -> JudgedLesson:
        ids, allowed = labels
        if not episodes:
            raise SetupError("a generated lesson has no supplied source-backed episodes")
        if content.severity not in self.policy.severities or not set(content.concepts) <= allowed:
            raise SetupError("lesson severity or concepts are outside configured vocabulary")
        if (content.status == "conflict") != bool(content.conflict.strip()):
            raise SetupError("lesson conflict status and explanation disagree")
        supported = {episode.note for episode in episodes}
        routes: list[LessonRoute] = []
        for route in content.routes:
            if any(note not in ids or ids[note] not in supported for note in route.notes):
                raise SetupError("lesson route cites unknown or unrelated evidence")
            routes.append(route.model_copy(update={"notes": tuple(ids[n] for n in route.notes)}))
        try:
            validate_support(tuple(episodes), tuple(routes))
        except ValueError as exc:
            raise SetupError(f"invalid lesson evidence: {exc}") from exc

        def replace(text: str) -> str:
            return LABEL.sub(lambda m: ids.get(m.group(), m.group()), text)

        mapped = content.model_copy(
            update={
                "statement": replace(content.statement),
                "mechanism": replace(content.mechanism),
                "conflict": replace(content.conflict),
                "routes": tuple(
                    route.model_copy(
                        update={
                            "condition": replace(route.condition),
                            "correction": replace(route.correction),
                        }
                    )
                    for route in routes
                ),
            }
        )
        stored = LessonContent.model_validate(mapped.model_dump(exclude={"nearest", "differs"}))
        return JudgedLesson(
            key, int(previous["revision"]) if previous else 0, stored, tuple(episodes)
        )


def checked_proposals(
    proposed: dict[str, ProposedConcept],
    vocabulary: Vocabulary,
    decided: dict[str, str],
    alias_min_characters: int,
) -> tuple[list[Proposal], list[dict[str, Any]]]:
    """The proposals that pass the guard, and the rejected ones with why (the source project
    ``Linker._proposals``). A name a review dropped or merged already exists as a decision; each
    accepted one joins the list the next is checked against."""
    accepted: list[Proposal] = []
    rejected: list[dict[str, Any]] = []
    working = vocabulary
    for name, item in proposed.items():
        if name in decided:
            into = decided[name]
            why = f"merged into {into}" if into else "dropped"
            rejected.append({"id": name, "problems": [f"id {name!r} was reviewed: {why}"]})
            continue
        concept = Concept(
            id=name,
            definition=item.definition,
            aliases=tuple(a.lower().strip() for a in item.aliases),
            write_suffixes=item.write_suffixes,
            operators=item.operators,
            status=UNCONFIRMED,
            origin=MEMORY_ORIGIN,
        )
        fires_on = item.fires_on.model_dump()
        not_on = item.not_on.model_dump()
        problems = guard(working, concept, fires_on, not_on, action_concepts, alias_min_characters)
        if problems:
            rejected.append({"id": name, "problems": problems})
            continue
        accepted.append(Proposal(concept, fires_on, not_on))
        working = working.with_proposed([concept])
    return accepted, rejected
