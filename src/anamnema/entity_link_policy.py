"""Neutralized automatic entity-linking semantics, separate from any graph mutation."""

from pathlib import Path
from typing import Self

from pydantic import Field, JsonValue, model_validator

from anamnema.archive_models import canonical
from anamnema.notes_policy import has_model_credentials
from anamnema.setup_config import Nonempty, StrictModel, load_policy


class EntityLinkPolicy(StrictModel):
    batch: int = Field(gt=0)
    max_input_bytes: int = Field(gt=0)
    max_roster_entities: int = Field(gt=0)
    max_name_characters: int = Field(gt=0)
    answer_tokens: int = Field(gt=0)
    unlinked_kinds: tuple[Nonempty, ...]
    proposal_types: tuple[Nonempty, ...]
    version: Nonempty
    instructions: Nonempty
    model_options: dict[str, JsonValue]
    # Entity types whose first mention brings no card: the assistant's own entity, say, which its
    # identity already holds. Optional, so an operator file written before it still loads.
    uncarded_types: tuple[Nonempty, ...] = ()

    @model_validator(mode="after")
    def controlled(self) -> Self:
        canonical(self.model_options)
        if has_model_credentials(self.model_options) or set(self.model_options) & {
            "model",
            "messages",
            "stream",
            "response_format",
            "max_tokens",
        }:
            raise ValueError(
                "entity-link options cannot replace controlled fields or contain credentials"
            )
        if not self.proposal_types or len(set(self.proposal_types)) != len(self.proposal_types):
            raise ValueError("entity proposal types must be distinct and nonempty")
        return self


def entity_link_policy(path: Path | None = None) -> EntityLinkPolicy:
    return load_policy(
        EntityLinkPolicy,
        "entity_linking.json",
        path,
        "entity-link policy cannot be read or validated",
    )
