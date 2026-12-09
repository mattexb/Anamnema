"""Which model runs each of the memory's jobs, and the API transport for a model of the user's.

``models.json`` names the models this install can reach and gives every job one of them:

- ``local``: the notes model served on this machine (llama.cpp), as installed;
- ``claude``: the Claude command-line judge, as installed;
- ``api``: any service that speaks the OpenAI-style chat API (``/chat/completions`` with a JSON
  schema answer), at an ``https`` address, with its key in the keyring (never in a file).

Jobs that write and judge notes run on ``local`` or an ``api`` model; jobs that read whole
briefings or web pages run on ``claude`` or an ``api`` model. A job can be moved to another model
in the settings; ``check`` asks the model for one small structured answer, so a model that cannot
answer in the required form is found before a real job meets it.
"""

import http.client
import json
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import Field, JsonValue, TypeAdapter, ValidationError, model_validator

from anamnema.archive_models import digest
from anamnema.model_provider import Provider
from anamnema.native_judge import Judgement
from anamnema.setup_config import Nonempty, SetupError, StrictModel, load_policy

OBJECT = TypeAdapter(dict[str, JsonValue])
# The jobs each kind of model may run: the notes jobs need the local route's structured calls,
# the reading jobs the judge's whole-document input.
LOCAL_JOBS = frozenset(
    {
        "notes",
        "merge",
        "cards",
        "lessons",
        "lesson-merge",
        "concept-links",
        "entity-links",
        "naming",
    }
)
JUDGE_JOBS = frozenset({"briefing", "web-facts", "card-growth"})
# Extraction needs the local route's token counting and chat template; it never runs on Claude.
LOCAL_ONLY_JOBS = frozenset({"notes"})


class LocalModel(StrictModel):
    """The installed local notes model."""

    kind: Literal["local"]


class ClaudeModel(StrictModel):
    """The installed Claude command-line judge.

    A writing job (one of the local jobs but ``notes``) may run on it too: ``deployment`` is then
    the judge deployment file it runs with, and ``model`` the model it chooses, in place of the
    deployment's own.
    """

    kind: Literal["claude"]
    deployment: Path | None = None
    model: Nonempty | None = None


class ApiModel(StrictModel):
    """A model of the user's behind an OpenAI-style chat API."""

    kind: Literal["api"]
    url: Annotated[str, Field(pattern=r"^https://[^\s/]+(?:/[^\s]*)?$")]
    model: Nonempty
    keyring_entry: Nonempty
    keyring_field: Nonempty
    timeout_seconds: float = Field(default=120, gt=0, allow_inf_nan=False)
    max_response_bytes: int = Field(default=4194304, gt=0)


Model = Annotated[LocalModel | ClaudeModel | ApiModel, Field(discriminator="kind")]


class ModelChoice(StrictModel):
    """The models this install reaches, and the one each job runs on."""

    models: dict[Nonempty, Model]
    jobs: dict[Nonempty, Nonempty]

    @model_validator(mode="after")
    def every_job_fits(self) -> Self:
        """Each job names a defined model of a kind that can run it."""
        for job, name in self.jobs.items():
            if job not in LOCAL_JOBS | JUDGE_JOBS:
                raise ValueError(f"unknown job {job}")
            if name not in self.models:
                raise ValueError(f"job {job} names undefined model {name}")
            model = self.models[name]
            kind = model.kind
            if job in JUDGE_JOBS and kind == "local":
                raise ValueError(f"job {job} cannot run on a {kind} model")
            if job in LOCAL_JOBS and isinstance(model, ClaudeModel):
                if job in LOCAL_ONLY_JOBS:
                    raise ValueError(f"job {job} cannot run on a {kind} model")
                if model.deployment is None or not model.deployment.is_absolute():
                    raise ValueError(f"job {job} on Claude needs an absolute judge deployment")
        return self

    def model_for(self, job: str) -> LocalModel | ClaudeModel | ApiModel:
        """The model ``job`` runs on."""
        return self.models[self.jobs[job]]


def model_choice(path: Path | None = None) -> ModelChoice:
    """The model choice in effect.

    Raises:
        SetupError: When it cannot be read or a job names a model that cannot run it.
    """
    return load_policy(ModelChoice, "models.json", path, "invalid model choice ({kind})")


class ApiProvider:
    """One OpenAI-style chat API, answering the same request bodies the local route sends."""

    def __init__(self, model: ApiModel, token: str) -> None:
        if not token or any(not 33 <= ord(character) <= 126 for character in token):
            raise SetupError("API model key is missing or has invalid bearer-header characters")
        self.model = model
        address = urllib.parse.urlsplit(model.url)
        self._host, self._path = address.netloc, address.path.rstrip("/") + "/chat/completions"
        self._headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}
        self.identity: dict[str, JsonValue] = {
            "alias": model.model,
            "kind": "api",
            "url": model.url,
        }

    def verify_model(self) -> None:
        """A remote model has no local file to check; its name is its identity."""

    def generate(self, body: dict[str, JsonValue]) -> str:
        """The answer text of one complete reply.

        Raises:
            SetupError: When the service fails, answers too much, or gives no complete answer.
        """
        connection = http.client.HTTPSConnection(self._host, timeout=self.model.timeout_seconds)
        try:
            connection.request("POST", self._path, json.dumps(body), self._headers)
            response = connection.getresponse()
            raw = response.read(self.model.max_response_bytes + 1)
        except (OSError, http.client.HTTPException) as exc:
            raise SetupError(f"API model unreachable ({type(exc).__name__})") from exc
        finally:
            connection.close()
        if len(raw) > self.model.max_response_bytes:
            raise SetupError("API model answer exceeded its bound")
        if response.status != http.client.OK:
            raise SetupError(f"API model refused the request (HTTP {response.status})")
        try:
            answer = OBJECT.validate_json(raw)
        except ValidationError as exc:
            raise SetupError("API model answer is not JSON") from exc
        choices = answer.get("choices")
        choice = choices[0] if isinstance(choices, list) and len(choices) == 1 else None
        message = choice.get("message") if isinstance(choice, dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(choice, dict) or choice.get("finish_reason") != "stop":
            raise SetupError("API model did not return one complete answer")
        if not isinstance(content, str):
            raise SetupError("API model did not return one complete answer")
        return content


@dataclass(frozen=True)
class ApiJudge:
    """A reading job on an API model: one strict structured answer, like the Claude judge."""

    provider: ApiProvider

    @property
    def identity(self) -> str:
        """The digest of the model the answers come from."""
        return digest(self.provider.identity)

    def judge[AnswerT: StrictModel](self, prompt: str, schema: type[AnswerT]) -> Judgement[AnswerT]:
        """Validate the answer against ``schema`` before returning it.

        Raises:
            SetupError: When the model fails or its answer does not fit.
        """
        body: dict[str, JsonValue] = {
            "model": self.provider.model.model,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": schema.model_json_schema()},
            },
        }
        raw = self.provider.generate(body)
        try:
            answer = schema.model_validate_json(raw)
        except ValidationError as exc:
            raise SetupError("API model answer does not fit the required form") from exc
        return Judgement(answer, (self.provider.model.model,), self.identity)


class Check(StrictModel):
    """The small answer a connection check asks for."""

    ok: bool


def check(provider: Provider) -> str:
    """Ask ``provider`` for one small structured answer; what it said, or why it failed."""
    body: dict[str, JsonValue] = {
        "model": str(provider.identity["alias"]),
        "stream": False,
        "max_tokens": 32,
        "messages": [{"role": "user", "content": 'Answer with the JSON object {"ok": true}.'}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "check", "schema": Check.model_json_schema()},
        },
    }
    try:
        answer = Check.model_validate_json(provider.generate(body))
    except SetupError as exc:
        return str(exc)
    except ValidationError:
        return "the model answered, but not in the required form"
    return "the model answers in the required form" if answer.ok else "the model answered no"


def runs_locally(job: str, choice: ModelChoice | None = None) -> bool:
    """Whether ``job`` runs on the installed local model, which needs its model file."""
    model = (choice or model_choice()).model_for(job)
    return isinstance(model, LocalModel)


def provider_for[L, C](
    job: str,
    local: Callable[[], L],
    secret: Callable[[str, str], str],
    choice: ModelChoice | None = None,
    claude: Callable[[ClaudeModel], C] | None = None,
) -> L | C | ApiProvider:
    """The model a writing job runs on: the installed local one, an API model of the user's, or
    the Claude judge.

    ``local`` builds the installed local model only when the job runs on it; ``secret`` looks a
    key up in the keyring; ``claude`` builds the Claude route from the chosen model.

    Raises:
        SetupError: When the job runs on Claude and no Claude route is given.
    """
    model = (choice or model_choice()).model_for(job)
    if isinstance(model, ApiModel):
        return ApiProvider(model, secret(model.keyring_entry, model.keyring_field))
    if isinstance(model, ClaudeModel):
        if claude is None:
            raise SetupError(f"job {job} runs on Claude, which this command cannot reach")
        return claude(model)
    return local()


def judge_for[J](
    job: str,
    claude: Callable[[], J],
    secret: Callable[[str, str], str],
    choice: ModelChoice | None = None,
) -> J | ApiJudge:
    """The model a reading job runs on: the installed Claude judge, or an API model."""
    model = (choice or model_choice()).model_for(job)
    if isinstance(model, ApiModel):
        return ApiJudge(ApiProvider(model, secret(model.keyring_entry, model.keyring_field)))
    return claude()
