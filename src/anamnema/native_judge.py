"""Structured tool-free judgement using the same bounded fresh-worker process transport."""

import re
from dataclasses import dataclass
from typing import Literal, Protocol, cast

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, model_validator

from anamnema.archive_models import canonical, digest
from anamnema.judge_config import JudgeConfig, JudgePolicy
from anamnema.setup_config import Nonempty, SetupError, StrictModel
from anamnema.snapshot_worker import run_worker


class NativeEnvelope(BaseModel):
    """Native metadata is extensible; the judgement-bearing fields remain strict."""

    model_config = ConfigDict(strict=True)
    is_error: bool
    subtype: Literal["success"]
    modelUsage: dict[Nonempty, dict[str, JsonValue]] = Field(min_length=1)
    structured_output: dict[str, JsonValue]

    @model_validator(mode="after")
    def success_only(self) -> NativeEnvelope:
        """A strict boolean false, not a false-like value, denotes native success."""
        if self.is_error:
            raise ValueError("native judgement failed")
        return self


SAFE_NAME = re.compile(r"[a-z_]{1,40}")
SAFE_PATH = re.compile(r"[A-Za-z0-9_.()]{1,120}( \([a-z_]{1,60}\))?")
SAFE_REQUEST = re.compile(r"[A-Za-z0-9]{1,64}")


class JudgePromptError(SetupError):
    """The prompt was refused before any worker started: empty, or over the byte limit."""

    def __init__(self, message: str, numbers: dict[str, int] | None = None) -> None:
        super().__init__(message)
        self.numbers = numbers or {}


class JudgeWorkerError(SetupError):
    """The worker could not start, failed, timed out or exited with an error."""


class JudgeEnvelopeError(SetupError):
    """The worker answered, but not with a structured success envelope."""

    def __init__(self, message: str, at: str = "") -> None:
        super().__init__(message)
        self.at = at


class JudgeAnswerError(SetupError):
    """The envelope was a success, but its structured answer does not fit the schema."""

    def __init__(self, message: str, at: str = "") -> None:
        super().__init__(message)
        self.at = at


def first_rejection(exc: ValidationError) -> str:
    """Where and why validation first failed: a field path and an error type, never a value."""
    errors = exc.errors()
    if not errors:
        return "unknown"
    place = ".".join(str(part) for part in errors[0]["loc"]) or "(root)"
    return f"{place} ({errors[0]['type']})"


def safe_details(exc: BaseException) -> dict[str, JsonValue]:
    """What may leave a process about a failure: its class name, whole numbers it carries and
    the schema path where validation failed. Never its message, which may quote input."""
    details: dict[str, JsonValue] = {"kind": type(exc).__name__}
    numbers: object = getattr(exc, "numbers", None)
    if isinstance(numbers, dict):
        for key, value in cast(dict[object, object], numbers).items():
            if type(value) is int and SAFE_NAME.fullmatch(str(key)):
                details[str(key)] = value
    at = getattr(exc, "at", None)
    if isinstance(exc, ValidationError):
        at = first_rejection(exc)
    if isinstance(at, str) and SAFE_PATH.fullmatch(at):
        details["at"] = at
    # The id a write was sent under: letters and digits only, so it can name nothing else.
    request = getattr(exc, "request", None)
    if isinstance(request, str) and SAFE_REQUEST.fullmatch(request):
        details["request"] = request
    return details


@dataclass(frozen=True)
class Judgement[AnswerT: StrictModel]:
    """A validated answer and the models actually reported by the native result envelope."""

    answer: AnswerT
    models: tuple[str, ...]
    identity: str


class Judge(Protocol):
    """What a reading job needs of a model: a strict answer to one prompt, and its identity."""

    @property
    def identity(self) -> str:
        """The digest of the model and policy the answers come from."""
        ...

    def judge[AnswerT: StrictModel](self, prompt: str, schema: type[AnswerT]) -> Judgement[AnswerT]:
        """One structured answer.

        Raises:
            SetupError: When the model fails or its answer does not fit.
        """
        ...


class NativeJudge:
    """Never falls back to free text, a live session, a shell or an unstructured answer."""

    def __init__(self, config: JudgeConfig, policy: JudgePolicy) -> None:
        self.config, self.policy = config, policy
        self.identity = digest(
            {"model": config.chosen_model, "policy": policy.model_dump(mode="json")}
        )

    def judge[AnswerT: StrictModel](self, prompt: str, schema: type[AnswerT]) -> Judgement[AnswerT]:
        """Validate the entire success envelope and schema before returning any judgement."""
        raw = self.envelope(prompt, schema.model_json_schema())
        return self._validated(raw, schema)

    def envelope(self, prompt: str, schema: dict[str, JsonValue]) -> str:
        """The worker's raw result envelope for one prompt held to ``schema`` (a JSON schema).

        Raises:
            JudgePromptError: When the prompt is empty or over the byte limit; nothing ran.
            JudgeWorkerError: When the worker fails.
        """
        size = len(prompt.encode("utf-8"))
        limit = self.policy.max_input_bytes
        if not prompt.strip():
            raise JudgePromptError(
                "judge prompt is empty; no worker was started", {"bytes": size, "limit": limit}
            )
        if size > limit:
            raise JudgePromptError(
                f"judge prompt is {size} bytes, over the configured limit of {limit}; no worker "
                "was started",
                {"bytes": size, "limit": limit},
            )
        command = [
            str(self.config.executable),
            self.policy.model_option,
            self.config.chosen_model,
            *self.policy.worker_arguments,
            self.policy.schema_option,
            canonical(schema).decode("utf-8"),
        ]
        try:
            return run_worker(
                command,
                self.config,
                self.policy,
                "native judge",
                input_text=prompt,
                input_limit=self.policy.max_input_bytes,
                registry=self.config.registry,
            )
        except SetupError as exc:
            raise JudgeWorkerError(str(exc)) from exc

    def structured_text(self, prompt: str, schema: dict[str, JsonValue]) -> str:
        """The structured answer of a successful envelope, as canonical JSON text.

        Raises:
            JudgePromptError: When the prompt was refused before the worker.
            JudgeWorkerError: When the worker fails.
            JudgeEnvelopeError: When its envelope is not a structured success.
        """
        envelope = _envelope(self.envelope(prompt, schema))
        return canonical(envelope.structured_output).decode("utf-8")

    def _validated[AnswerT: StrictModel](
        self, raw: str, schema: type[AnswerT]
    ) -> Judgement[AnswerT]:
        envelope = _envelope(raw)
        try:
            answer = schema.model_validate_json(canonical(envelope.structured_output))
        except ValidationError as exc:
            at = first_rejection(exc)
            raise JudgeAnswerError(
                f"native judge answer does not fit its schema at {at}", at
            ) from exc
        models = tuple(sorted(envelope.modelUsage))
        return Judgement(answer, models, digest([self.identity, list(models)]))


def _envelope(raw: str) -> NativeEnvelope:
    """The worker's output as a structured success envelope.

    Raises:
        JudgeEnvelopeError: Naming the first rejected field, never its value.
    """
    try:
        return NativeEnvelope.model_validate_json(raw)
    except ValidationError as exc:
        at = first_rejection(exc)
        raise JudgeEnvelopeError(
            f"native judge returned no structured success envelope: first rejected at {at}", at
        ) from exc
