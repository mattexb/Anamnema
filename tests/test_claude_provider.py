"""A writing job answered by the Claude judge: the local route's request body, a real worker."""

import json

import pytest
from test_native_judge import judge as judge
from test_native_judge import reply, success

from anamnema import local_model
from anamnema.claude_provider import ClaudeProvider
from anamnema.llama_provider import structured
from anamnema.model_choice import ClaudeModel
from anamnema.setup_config import SetupError, StrictModel


class Answer(StrictModel):
    agreed: bool


def test_the_request_body_is_answered_by_the_judge_with_the_jobs_model(judge):
    provider = ClaudeProvider(judge.config, judge.policy)
    reply(judge, success())
    answer = structured(provider, "synthetic evidence", Answer, ({"temperature": 1.0}, 64), "test")
    assert answer.agreed is True
    assert provider.identity == {"alias": "explicit-fixture", "kind": "claude"}
    provider.verify_model()
    args = json.loads((judge.config.cwd / "args.json").read_text(encoding="utf-8"))
    assert args[:2] == ["--model", "explicit-fixture"]
    assert json.loads(args[args.index("--json-schema") + 1]) == Answer.model_json_schema()
    assert "temperature" not in json.dumps(args)


@pytest.mark.parametrize(
    "body",
    [
        {"messages": [], "response_format": {"json_schema": {"schema": {}}}},
        {"messages": [{"role": "user", "content": "x"}], "response_format": {}},
    ],
)
def test_a_body_without_one_message_and_a_schema_is_refused(judge, body):
    with pytest.raises(SetupError, match="one user message and an answer schema"):
        ClaudeProvider(judge.config, judge.policy).generate(body)


def test_a_failed_envelope_is_a_setup_error(judge):
    reply(judge, success(is_error=True))
    provider = ClaudeProvider(judge.config, judge.policy)
    with pytest.raises(SetupError, match="invalid structured success envelope"):
        structured(provider, "synthetic evidence", Answer, ({}, 64), "test")


def test_the_route_reads_the_deployment_and_takes_the_jobs_model(judge, tmp_path):
    deployment = tmp_path / "deployment.json"
    config = {"executable": str(judge.config.executable), "cwd": str(tmp_path), "model": "a"}
    deployment.write_text(json.dumps(config), encoding="utf-8")
    chosen = local_model.claude_route(ClaudeModel(kind="claude", deployment=deployment, model="b"))
    assert chosen.identity["alias"] == "b"
    plain = local_model.claude_route(ClaudeModel(kind="claude", deployment=deployment))
    assert plain.identity["alias"] == "a"
    with pytest.raises(SetupError, match="needs a judge deployment"):
        local_model.claude_route(ClaudeModel(kind="claude"))
