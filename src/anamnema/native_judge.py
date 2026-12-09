"""Structured tool-free judgement using the same bounded fresh-worker process transport."""

from dataclasses import dataclass
from typing import Literal, Protocol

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
            SetupError: When the prompt is empty or too large, or the worker fails.
        """
        if not prompt.strip() or len(prompt.encode("utf-8")) > self.policy.max_input_bytes:
            raise SetupError("judge prompt is empty or exceeds configured byte limit")
        command = [
            str(self.config.executable),
            self.policy.model_option,
            self.config.chosen_model,
            *self.policy.worker_arguments,
            self.policy.schema_option,
            canonical(schema).decode("utf-8"),
        ]
        return run_worker(
            command,
            self.config,
            self.policy,
            "native judge",
            input_text=prompt,
            input_limit=self.policy.max_input_bytes,
            registry=self.config.registry,
        )

    def structured_text(self, prompt: str, schema: dict[str, JsonValue]) -> str:
        """The structured answer of a successful envelope, as canonical JSON text.

        Raises:
            SetupError: When the worker fails or its envelope is not a structured success.
        """
        try:
            envelope = NativeEnvelope.model_validate_json(self.envelope(prompt, schema))
        except (ValueError, TypeError, ValidationError) as exc:
            raise SetupError(
                "native judge returned an invalid structured success envelope"
            ) from exc
        return canonical(envelope.structured_output).decode("utf-8")

    def _validated[AnswerT: StrictModel](
        self, raw: str, schema: type[AnswerT]
    ) -> Judgement[AnswerT]:
        try:
            envelope = NativeEnvelope.model_validate_json(raw)
            answer = schema.model_validate_json(canonical(envelope.structured_output))
        except (ValueError, TypeError, ValidationError) as exc:
            raise SetupError(
                "native judge returned an invalid structured success envelope"
            ) from exc
        models = tuple(sorted(envelope.modelUsage))
        return Judgement(answer, models, digest([self.identity, list(models)]))
