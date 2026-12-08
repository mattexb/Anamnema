"""Explicit public repeat-judge policy, separate from extraction model settings."""

from pathlib import Path
from typing import Annotated, Self

from pydantic import Field, JsonValue, model_validator

from anamnema.archive_models import canonical
from anamnema.setup_config import Nonempty, StrictModel, load_policy


class MergePolicy(StrictModel):
    """Bound candidate work and structured judgments; no private model command."""

    enabled: bool
    similarity: Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
    candidates: Annotated[int, Field(gt=0)]
    batch_pairs: Annotated[int, Field(gt=0)]
    note_characters: Annotated[int, Field(gt=0)]
    answer_tokens: Annotated[int, Field(gt=0)]
    instructions: Nonempty
    model_options: dict[str, JsonValue]

    @model_validator(mode="after")
    def reserved_options(self) -> Self:
        """Call identity, schema and budget cannot be overwritten by model options."""
        if set(self.model_options) & {
            "model",
            "messages",
            "response_format",
            "max_tokens",
            "stream",
        }:
            raise ValueError("merge model options contain reserved request keys")
        canonical(self.model_options)
        return self


def merge_policy(path: Path | None = None) -> MergePolicy:
    """Read complete project policy without opening a model, keyring or database."""
    return load_policy(
        MergePolicy, "merge.json", path, "merge configuration cannot be read or validated"
    )
