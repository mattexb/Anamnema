"""Nonsecret service routes, resource limits and instance-keyring selectors."""

from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, model_validator

from anamnema.search_services import Route
from anamnema.setup_config import Endpoint, Nonempty, StrictModel, load_policy


class Access(StrictModel):
    """Only the keyring selector is configuration; never the bearer itself."""

    instance: Nonempty
    entry: Nonempty
    field: Nonempty


class ServiceEndpoint(Endpoint):
    """Where the memory service listens, and the scheme its clients call it with."""

    scheme: Literal["http", "https"]

    def url(self, path: str = "") -> str:
        """The service's address with ``path`` appended; an IPv6 host is bracketed."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{self.scheme}://{host}:{self.port}{path}"


class ServiceSettings(StrictModel):
    """Every data and health route is authenticated independently of a proxy."""

    schema_version: Literal[1]
    bind: ServiceEndpoint
    health_path: Route
    openapi_path: Route
    search_path: Route
    note_path: Route
    source_path: Route
    correction_path: Route
    history_path: Route
    entity_path: Route
    card_path: Route
    unmerge_path: Route
    lesson_path: Route
    advice_path: Route
    notes_batch_path: Route
    concepts_path: Route
    mentions_path: Route
    entity_questions_path: Route
    embed_path: Route
    usefulness_path: Route
    # Optional, so a service file written before it still loads.
    lesson_conflicts_path: Route = "/v1/lessons/conflicts"
    start_path: Route = "/v1/start"
    concept_command_path: Route = "/v1/commands/concept"
    unmerge_command_path: Route = "/v1/commands/unmerge"
    check_command_path: Route = "/v1/commands/check"
    reword_command_path: Route = "/v1/commands/reword"
    remember_command_path: Route = "/v1/commands/remember"
    max_request_bytes: Annotated[int, Field(gt=0)]
    max_response_bytes: Annotated[int, Field(gt=0)]
    body_timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    requests_per_period: Annotated[int, Field(gt=0)]
    rate_period_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    max_inflight: Annotated[int, Field(gt=0)]
    # How long a typed command waits for one answer before its outcome is reported unknown.
    client_timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 30.0
    access: tuple[Access, ...]

    @model_validator(mode="after")
    def unambiguous(self) -> Self:
        """Reject route collisions and duplicate instance credentials."""
        routes = [
            self.health_path,
            self.openapi_path,
            self.search_path,
            self.note_path,
            self.source_path,
            self.correction_path,
            self.history_path,
            self.entity_path,
            self.card_path,
            self.unmerge_path,
            self.lesson_path,
            self.advice_path,
            self.notes_batch_path,
            self.concepts_path,
            self.mentions_path,
            self.entity_questions_path,
            self.embed_path,
            self.usefulness_path,
            self.lesson_conflicts_path,
            self.start_path,
            self.concept_command_path,
            self.unmerge_command_path,
            self.check_command_path,
            self.reword_command_path,
            self.remember_command_path,
        ]
        if len(set(routes)) != len(routes):
            raise ValueError("service routes must be distinct")
        if len({entry.instance for entry in self.access}) != len(self.access):
            raise ValueError("service access repeats an instance")
        return self


def load_service(path: Path | None = None) -> ServiceSettings:
    """An empty access list is a planning default and cannot start a service."""
    return load_policy(
        ServiceSettings, "memory_service.json", path, "invalid service configuration ({kind})"
    )
