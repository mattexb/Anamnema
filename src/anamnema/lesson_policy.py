"""Neutral source-aligned lesson bounds and operator concept vocabulary."""

from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, JsonValue, model_validator

from anamnema.archive_models import canonical
from anamnema.setup_config import Nonempty, StrictModel, load_policy


class LessonPolicy(StrictModel):
    """No private runner, catalogue, host or hidden model selection."""

    batch: Annotated[int, Field(gt=0)]
    candidates: Annotated[int, Field(gt=0)]
    source_rows: Annotated[int, Field(gt=0)]
    row_characters: Annotated[int, Field(gt=0)]
    answer_tokens: Annotated[int, Field(gt=0)]
    max_lessons: Annotated[int, Field(gt=0)]
    # A refused placement is not evidence. After this many attempts require explicit rejudging.
    refusal_limit: Annotated[int, Field(gt=0)] = 3
    minimum_events: Annotated[int, Field(gt=0)]
    word_kinds: tuple[Nonempty, ...]
    system_projects: dict[str, tuple[Nonempty, ...]]
    unbacked_prefix: Nonempty
    evidence_types: tuple[Nonempty, ...]
    severities: tuple[Nonempty, ...]
    concepts: dict[str, Nonempty]
    instructions: Nonempty
    # No longer read: concepts are proposed by the note-to-concept linker (concept_links.json).
    # Kept so an operator file written before still loads.
    propose_instructions: str = ""
    proposal_alias_min_characters: Annotated[int, Field(gt=0)]
    model_options: dict[str, JsonValue]
    # A note of these kinds (the owner's rulings) also meets up to ``concept_candidates``
    # lessons sharing its activity, beyond the nearest. Optional,
    # so an operator file written before still loads; 0 turns it off.
    ruling_kinds: tuple[Nonempty, ...] = ("rule", "decision")
    concept_candidates: Annotated[int, Field(ge=0)] = 10
    # An activity with at most this many live lessons is given whole; a larger one only its
    # ``concept_candidates`` closest.
    concept_all_up_to: Annotated[int, Field(ge=0)] = 30
    # A lesson just made that has a twin at the merge similarity goes to the merge judge with it
    # in the same run; optional, so an older operator file still loads.
    merge_at_birth: bool = True
    # The most UTF-8 bytes one lesson prompt may take. Existing lessons go in nearest first and
    # the farthest are left out to stay within it, counted; a judgement made without them never
    # creates a lesson or calls a note unresolved (see ``LessonWriter.judged``). It may not
    # pass the judge's own input limit. Optional, so an older operator file still loads.
    max_prompt_bytes: Annotated[int, Field(gt=0)] = 60000

    @model_validator(mode="after")
    def coherent(self) -> Self:
        """Protect structured request fields and validate configured vocabularies."""
        if any(
            not values or len(set(values)) != len(values)
            for values in (self.evidence_types, self.severities)
        ):
            raise ValueError("lesson evidence and severity lists must be distinct and nonempty")
        if any(not key.strip() for key in self.concepts):
            raise ValueError("lesson concept names must be nonempty")
        if not set(self.word_kinds) <= set(self.evidence_types):
            raise ValueError("lesson admission word kinds must be configured evidence types")
        if set(self.model_options) & {
            "model",
            "messages",
            "stream",
            "response_format",
            "max_tokens",
        }:
            raise ValueError("lesson options cannot replace controlled request fields")
        canonical(self.model_options)
        return self


def lesson_policy(path: Path | None = None) -> LessonPolicy:
    """Read complete public policy without model or infrastructure access."""
    return load_policy(
        LessonPolicy, "lessons.json", path, "lesson policy cannot be read or validated"
    )
