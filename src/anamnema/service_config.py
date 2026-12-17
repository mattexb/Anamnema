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
    fit_command_path: Route = "/v1/commands/fit"
    project_command_path: Route = "/v1/commands/project"
    rating_command_path: Route = "/v1/commands/rating"
    stopped_command_path: Route = "/v1/commands/lessons-stopped"
    lesson_write_command_path: Route = "/v1/commands/lesson-write"
    identity_command_path: Route = "/v1/commands/identity"
    clean_command_path: Route = "/v1/commands/clean"
    audit_command_path: Route = "/v1/commands/audit"
    loop_command_path: Route = "/v1/commands/loop"
    image_command_path: Route = "/v1/commands/image"
    entity_command_path: Route = "/v1/commands/entities"
    card_command_path: Route = "/v1/commands/card"
    card_build_path: Route = "/v1/commands/build-cards"
    lesson_build_path: Route = "/v1/commands/build-lessons"
    clean_apply_path: Route = "/v1/commands/clean-apply"
    image_upload_path: Route = "/v1/commands/image-upload"
    image_download_path: Route = "/v1/commands/image-download"
    naming_path: Route = "/v1/commands/name-notes"
    link_concepts_path: Route = "/v1/commands/link-concepts"
    link_entities_path: Route = "/v1/commands/link-entities"
    merge_lessons_path: Route = "/v1/commands/merge-lessons"
    brief_path: Route = "/v1/commands/brief"
    brief_stored_path: Route = "/v1/commands/brief-stored"
    archive_records_path: Route = "/v1/commands/archive-records"
    capture_path: Route = "/v1/commands/capture"
    capture_growth_path: Route = "/v1/commands/capture-growth"
    chunk_read_path: Route = "/v1/commands/extraction-chunk-read"
    chunk_path: Route = "/v1/commands/extraction-chunk"
    store_window_path: Route = "/v1/commands/store-window"
    web_store_path: Route = "/v1/commands/web-store"
    archive_complete_path: Route = "/v1/commands/archive-complete"
    archive_manifest_path: Route = "/v1/commands/archive-manifest"
    brief_resolve_path: Route = "/v1/brief/resolve"
    capture_failure_path: Route = "/v1/commands/capture-failure"
    snapshot_archive_path: Route = "/v1/commands/snapshot-archive"
    snapshot_pair_path: Route = "/v1/commands/snapshot-pair"
    max_request_bytes: Annotated[int, Field(gt=0)]
    max_response_bytes: Annotated[int, Field(gt=0)]
    body_timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    requests_per_period: Annotated[int, Field(gt=0)]
    rate_period_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    max_inflight: Annotated[int, Field(gt=0)]
    # How long a typed command waits for one answer before its outcome is reported unknown.
    client_timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 30.0
    # A check also waits for any card and lesson rebuilds following the correction.
    check_timeout_seconds: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 70.0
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
            self.fit_command_path,
            self.project_command_path,
            self.rating_command_path,
            self.stopped_command_path,
            self.lesson_write_command_path,
            self.identity_command_path,
            self.clean_command_path,
            self.audit_command_path,
            self.loop_command_path,
            self.image_command_path,
            self.entity_command_path,
            self.card_command_path,
            self.card_build_path,
            self.lesson_build_path,
            self.clean_apply_path,
            self.image_upload_path,
            self.image_download_path,
            self.naming_path,
            self.link_concepts_path,
            self.link_entities_path,
            self.merge_lessons_path,
            self.brief_path,
            self.brief_stored_path,
            self.archive_records_path,
            self.capture_path,
            self.capture_growth_path,
            self.chunk_read_path,
            self.chunk_path,
            self.store_window_path,
            self.web_store_path,
            self.archive_complete_path,
            self.archive_manifest_path,
            self.brief_resolve_path,
            self.capture_failure_path,
            self.snapshot_archive_path,
            self.snapshot_pair_path,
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
