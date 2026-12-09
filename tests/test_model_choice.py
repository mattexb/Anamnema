"""Which model runs each job: the shipped choice, an API model of the user's, its transport and
the connection check."""

import json

import pytest

from anamnema import model_choice, settings_files
from anamnema.model_choice import (
    ApiJudge,
    ApiModel,
    ApiProvider,
    Check,
    check,
    judge_for,
    provider_for,
)
from anamnema.setup_config import SetupError

API = {
    "kind": "api",
    "url": "https://models.example.test/v1",
    "model": "example-large",
    "keyring_entry": "example",
    "keyring_field": "key",
}


class Response:
    def __init__(self, status: int, body: bytes) -> None:
        self.status, self.body = status, body

    def read(self, limit: int) -> bytes:
        return self.body[:limit]


class Connection:
    """A stand-in HTTPS connection that answers with what the test queued."""

    answers: list[object] = []
    sent: list[tuple[str, str, str, dict[str, str], float]] = []

    def __init__(self, host: str, timeout: float) -> None:
        self.host, self.timeout = host, timeout

    def request(self, method, path, body, headers):
        type(self).sent.append((self.host, method + " " + path, body, headers, self.timeout))

    def getresponse(self):
        answer = type(self).answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def close(self):
        pass


def _reply(content: object, finish: str = "stop", status: int = 200) -> Response:
    body = {"choices": [{"finish_reason": finish, "message": {"content": content}}]}
    return Response(status, json.dumps(body).encode())


@pytest.fixture
def wire(monkeypatch):
    Connection.answers, Connection.sent = [], []
    monkeypatch.setattr(model_choice.http.client, "HTTPSConnection", Connection)
    return Connection


def _api_choice(job: str):
    settings_files.save("models.json", {"models": {"mine": API}, "jobs": {job: "mine"}})
    return model_choice.model_choice()


def test_the_shipped_choice_runs_notes_locally_and_reading_on_claude():
    choice = model_choice.model_choice()
    assert choice.model_for("notes").kind == "local"
    assert choice.model_for("briefing").kind == "claude"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"jobs": {"invented": "local"}}, "unknown job invented"),
        ({"jobs": {"notes": "absent"}}, "undefined model absent"),
        ({"jobs": {"notes": "claude"}}, "cannot run on a claude model"),
        ({"jobs": {"briefing": "local"}}, "cannot run on a local model"),
        ({"models": {"bad": {**API, "url": "http://plain.example.test"}}}, "invalid model"),
    ],
)
def test_a_choice_that_cannot_work_is_refused(change, message):
    settings_files.save("models.json", change)
    with pytest.raises(SetupError, match="invalid model choice"):
        model_choice.model_choice()


def test_a_job_on_an_api_model_gets_the_api_transport(wire):
    keys = []

    def secret(entry, field):
        keys.append((entry, field))
        return "secret-token"

    provider = provider_for("notes", lambda: "local", secret, _api_choice("notes"))
    assert isinstance(provider, ApiProvider)
    assert keys == [("example", "key")]
    assert provider.identity == {"alias": "example-large", "kind": "api", "url": API["url"]}
    provider.verify_model()
    assert provider_for("merge", lambda: "local", secret, _api_choice("notes")) == "local"
    judge = judge_for("briefing", lambda: "claude", secret, _api_choice("briefing"))
    assert isinstance(judge, ApiJudge)
    assert judge_for("web-facts", lambda: "claude", secret, _api_choice("briefing")) == "claude"


def test_the_api_transport_posts_the_body_and_reads_one_answer(wire):
    wire.answers.append(_reply('{"ok": true}'))
    provider = ApiProvider(ApiModel.model_validate(API), "secret-token")
    assert provider.generate({"model": "example-large"}) == '{"ok": true}'
    host, call, body, headers, timeout = wire.sent[0]
    assert (host, call) == ("models.example.test", "POST /v1/chat/completions")
    assert json.loads(body) == {"model": "example-large"}
    assert headers["Authorization"] == "Bearer secret-token"
    assert timeout == 120


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (OSError("refused"), "unreachable"),
        (Response(200, b"x" * 5000), "exceeded its bound"),
        (Response(401, b"{}"), "HTTP 401"),
        (Response(200, b"not json"), "not JSON"),
        (_reply("cut", finish="length"), "one complete answer"),
        (_reply(None), "one complete answer"),
    ],
)
def test_a_failing_service_is_a_setup_error_naming_why(wire, answer, message):
    wire.answers.append(answer)
    model = ApiModel.model_validate({**API, "max_response_bytes": 1000})
    with pytest.raises(SetupError, match=message):
        ApiProvider(model, "secret-token").generate({})


@pytest.mark.parametrize("token", ["", "has space"])
def test_a_key_that_cannot_be_a_bearer_is_refused(token):
    with pytest.raises(SetupError, match="bearer"):
        ApiProvider(ApiModel.model_validate(API), token)


def test_the_api_judge_validates_its_answer(wire):
    judge = ApiJudge(ApiProvider(ApiModel.model_validate(API), "secret-token"))
    wire.answers.append(_reply('{"ok": true}'))
    judgement = judge.judge("Is it ok?", Check)
    assert judgement.answer.ok is True
    assert judgement.models == ("example-large",)
    assert judgement.identity == judge.identity
    sent = json.loads(wire.sent[0][2])
    assert sent["response_format"]["json_schema"]["schema"] == Check.model_json_schema()
    wire.answers.append(_reply('{"other": 1}'))
    with pytest.raises(SetupError, match="required form"):
        judge.judge("Is it ok?", Check)


def test_the_connection_check_says_what_the_model_did(wire):
    provider = ApiProvider(ApiModel.model_validate(API), "secret-token")
    wire.answers.append(_reply('{"ok": true}'))
    assert check(provider) == "the model answers in the required form"
    wire.answers.append(_reply('{"ok": false}'))
    assert check(provider) == "the model answered no"
    wire.answers.append(_reply("plain words"))
    assert check(provider) == "the model answered, but not in the required form"
    wire.answers.append(Response(500, b"{}"))
    assert check(provider) == "API model refused the request (HTTP 500)"


def _claude_choice(job: str, deployment: object):
    model = {"kind": "claude", "deployment": deployment, "model": "fixture-middle"}
    settings_files.save("models.json", {"models": {"sonnet": model}, "jobs": {job: "sonnet"}})
    return model_choice.model_choice()


@pytest.mark.parametrize("deployment", [None, "relative/judge.json"])
def test_a_writing_job_on_claude_needs_an_absolute_deployment(deployment):
    with pytest.raises(SetupError, match="invalid model choice"):
        _claude_choice("lessons", deployment)


def test_a_writing_job_on_claude_takes_the_claude_route(tmp_path):
    choice = _claude_choice("lessons", str(tmp_path / "judge.json"))
    built = []

    def claude(model):
        built.append(model)
        return "claude-route"

    assert provider_for("lessons", lambda: "local", lambda *_: "", choice, claude) == "claude-route"
    assert built[0].model == "fixture-middle"
    assert provider_for("cards", lambda: "local", lambda *_: "", choice, claude) == "local"
    with pytest.raises(SetupError, match="runs on Claude"):
        provider_for("lessons", lambda: "local", lambda *_: "", choice)


def test_only_a_job_on_the_local_model_needs_a_model_file(tmp_path):
    choice = _claude_choice("lessons", str(tmp_path / "judge.json"))
    assert not model_choice.runs_locally("lessons", choice)
    settings_files.save(
        "models.json", {"models": {"here": {"kind": "local"}}, "jobs": {"lessons": "here"}}
    )
    assert model_choice.runs_locally("lessons")
