"""Bounded local extraction execution and result-collection settings."""

import re
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from anamnema.setup_config import Nonempty, RemoteEndpoint, StrictModel, load_policy


class ExtractionConfig(StrictModel):
    """Deployment values separate from result-shaping model/prompt policy."""

    schema_version: int = Field(ge=1, le=1)
    timeout_seconds: float = Field(gt=0, allow_inf_nan=False)
    slow_chunk_seconds: float = Field(gt=0, allow_inf_nan=False)
    pause_every: int = Field(ge=0)
    pause_seconds: float = Field(ge=0, allow_inf_nan=False)
    max_response_bytes: int = Field(gt=0)
    max_request_bytes: int = Field(gt=0)
    max_model_bytes: int = Field(gt=0)
    hash_block_bytes: int = Field(gt=0)
    chunks_collection: Nonempty
    attempts_collection: Nonempty
    props_path: Nonempty
    chat_path: Nonempty
    template_path: Nonempty
    tokenize_path: Nonempty
    model_keyring_entry: Nonempty | None
    model_keyring_field: Nonempty | None
    model_identity: Literal["local-file", "operator-attested-remote"] = "local-file"
    max_attestation_bytes: int = Field(default=65536, gt=0)
    model_https: RemoteEndpoint | None = None
    model_ca_file: Path | None = None

    @field_validator("chunks_collection", "attempts_collection")
    @classmethod
    def collection_identifier(cls, value: str) -> str:
        """Public result collections use simple identifiers, never command/system names."""
        if re.fullmatch(r"[A-Za-z_]\w*", value, re.ASCII) is None:
            raise ValueError("invalid result collection identifier")
        return value

    @field_validator("props_path", "chat_path", "template_path", "tokenize_path")
    @classmethod
    def local_route(cls, value: str) -> str:
        """Routes cannot replace the validated local connection target."""
        if not value.startswith("/") or value.startswith("//") or "\r" in value or "\n" in value:
            raise ValueError("invalid local model route")
        return value

    @model_validator(mode="after")
    def separate_collections(self) -> Self:
        """Execution state and immutable successful results have distinct owners."""
        if self.chunks_collection == self.attempts_collection:
            raise ValueError("extraction collections must be distinct")
        if (self.model_keyring_entry is None) != (self.model_keyring_field is None):
            raise ValueError("model credential entry and field must be selected together")
        if self.model_https is not None and self.model_identity != "operator-attested-remote":
            raise ValueError("an HTTPS notes model needs operator-attested remote identity")
        if self.model_ca_file is not None and (
            self.model_https is None or not self.model_ca_file.is_absolute()
        ):
            raise ValueError("a model CA file needs an HTTPS notes model and an absolute path")
        return self


def extraction_config(path: Path | None = None) -> ExtractionConfig:
    """Read complete public settings, never a private model runner configuration."""
    return load_policy(
        ExtractionConfig,
        "extraction.json",
        path,
        "extraction configuration cannot be read or validated",
    )
