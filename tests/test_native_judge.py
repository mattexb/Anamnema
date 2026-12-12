"""Real temporary child processes test the transport, not native Claude compatibility."""

import hashlib
import json
import sys

import pytest
from pydantic import ValidationError

from anamnema.judge_config import JudgeConfig, JudgePolicy, judge_policy
from anamnema.native_judge import (
    JudgeAnswerError,
    JudgeEnvelopeError,
    JudgePromptError,
    JudgeWorkerError,
    NativeJudge,
)
from anamnema.setup_config import SetupError, StrictModel
from anamnema.worker_registry import RegistryConfig


class Answer(StrictModel):
    agreed: bool


WORKER = """import hashlib, json, pathlib, sys, time
root = pathlib.Path.cwd()
args = sys.argv[1:]
(root / "args.json").write_text(json.dumps(args), encoding="utf-8")
request = json.loads((root / "reply.json").read_text(encoding="utf-8"))
if request == "duplex":
    sys.stderr.write("x" * 262144)
    sys.stderr.flush()
incoming = sys.stdin.buffer.read()
(root / "input.sha256").write_text(hashlib.sha256(incoming).hexdigest(), encoding="utf-8")
if request == "sleep":
    time.sleep(60)
elif request == "overflow":
    print("x" * 100000)
elif request == "duplex":
    print(json.dumps({"is_error": False, "subtype": "success", "modelUsage": {"fixture": {}},
                      "structured_output": {"agreed": True}}))
else:
    print(json.dumps(request))
"""


def success(**changes):
    return {
        "is_error": False,
        "subtype": "success",
        "modelUsage": {"fixture-model": {}},
        "structured_output": {"agreed": True},
        **changes,
    }


@pytest.fixture
def judge(tmp_path):
    executable = tmp_path / "fixture-worker"
    executable.write_text(f"#!{sys.executable}\n" + WORKER, encoding="utf-8")
    executable.chmod(0o700)
    config = JudgeConfig(executable=executable, cwd=tmp_path, model="explicit-fixture")
    policy = judge_policy().model_copy(update={"timeout_seconds": 2.0})
    return NativeJudge(config, policy)


def reply(judge, value):
    (judge.config.cwd / "reply.json").write_text(json.dumps(value), encoding="utf-8")


def test_real_worker_stdin_privacy_security_floor_and_reported_model(judge):
    reply(judge, success())
    result = judge.judge("synthetic evidence", Answer)
    assert result.answer.agreed is True
    assert result.models == ("fixture-model",)
    assert result.identity != judge.identity
    args = json.loads((judge.config.cwd / "args.json").read_text(encoding="utf-8"))
    assert "synthetic evidence" not in json.dumps(args)
    assert args[-2] == "--json-schema"
    assert (judge.config.cwd / "input.sha256").read_text(encoding="utf-8") == hashlib.sha256(
        b"synthetic evidence"
    ).hexdigest()
    assert args[:2] == ["--model", "explicit-fixture"]
    assert json.loads(args[args.index("--json-schema") + 1]) == Answer.model_json_schema()
    assert args[2 : 2 + len(judge.policy.worker_arguments)] == list(judge.policy.worker_arguments)


def test_large_stdin_and_stderr_are_transferred_without_pipe_deadlock(judge):
    reply(judge, "duplex")
    prompt = "synthetic evidence " * 8192
    judge.policy = judge.policy.model_copy(update={"max_input_bytes": len(prompt.encode())})
    assert judge.judge(prompt, Answer).answer.agreed is True
    assert (judge.config.cwd / "input.sha256").read_text(encoding="utf-8") == hashlib.sha256(
        prompt.encode()
    ).hexdigest()


def test_registered_judge_does_not_register_or_remove_its_working_directory(judge):
    registry = RegistryConfig(
        records_dir=judge.config.cwd / "records", folder_roots=(judge.config.cwd / "inputs",)
    )
    judge.config = judge.config.model_copy(update={"registry": registry})
    judge.policy = judge.policy.model_copy(update={"timeout_seconds": 5.0})
    reply(judge, success())
    assert judge.judge("synthetic evidence", Answer).answer.agreed
    assert judge.config.cwd.is_dir()
    assert (judge.config.cwd / "reply.json").is_file()
    assert not list(registry.records_dir.glob("*.json"))


@pytest.mark.parametrize(
    "value",
    [
        [],
        success(is_error="false"),
        success(is_error=0),
        success(is_error=True),
        success(subtype="error_during_execution"),
        success(modelUsage={}),
        success(structured_output=None),
        {"result": '{"agreed":true}'},
    ],
)
def test_error_free_text_or_malformed_envelope_never_returns_a_judgement(judge, value):
    reply(judge, value)
    with pytest.raises(JudgeEnvelopeError, match="no structured success envelope") as caught:
        judge.judge("synthetic evidence", Answer)
    assert "synthetic evidence" not in str(caught.value)


def test_an_answer_outside_the_schema_is_its_own_error_naming_the_field(judge):
    reply(judge, success(structured_output={"agreed": "private words"}))
    with pytest.raises(JudgeAnswerError, match=r"at agreed \(bool_type\)") as caught:
        judge.judge("synthetic evidence", Answer)
    assert "private words" not in str(caught.value)


def test_an_envelope_error_names_the_first_rejected_field_without_its_value(judge):
    reply(judge, success(subtype="private words"))
    with pytest.raises(JudgeEnvelopeError, match=r"at subtype \(literal_error\)") as caught:
        judge.structured_text("synthetic evidence", Answer.model_json_schema())
    assert "private words" not in str(caught.value)


def test_a_prompt_over_the_limit_names_its_size_and_starts_no_worker(judge):
    reply(judge, success())
    judge.policy = judge.policy.model_copy(update={"max_input_bytes": 8})
    for call in (judge.judge, judge.structured_text):
        with pytest.raises(JudgePromptError, match="is 18 bytes, over the configured limit of 8"):
            call("synthetic evidence", Answer if call == judge.judge else {})
    assert not (judge.config.cwd / "args.json").exists()


def test_a_failing_worker_is_a_worker_error_not_an_envelope_error(judge):
    reply(judge, "sleep")
    judge.policy = judge.policy.model_copy(update={"timeout_seconds": 0.5})
    with pytest.raises(JudgeWorkerError, match="timed out"):
        judge.structured_text("synthetic evidence", Answer.model_json_schema())


def test_input_bound_prevents_starting_any_child(judge):
    judge.policy = judge.policy.model_copy(update={"max_input_bytes": 3})
    for prompt, message in (("", "is empty"), ("èè", "over the configured limit of 3")):
        with pytest.raises(JudgePromptError, match=message):
            judge.judge(prompt, Answer)
    assert not (judge.config.cwd / "args.json").exists()


@pytest.mark.parametrize("behavior,message", [("sleep", "timed out"), ("overflow", "bound")])
def test_worker_deadline_and_output_bound_are_visible(judge, behavior, message):
    reply(judge, behavior)
    judge.policy = judge.policy.model_copy(
        update={"timeout_seconds": 0.5, "max_output_bytes": 4096}
    )
    with pytest.raises(SetupError, match=message):
        judge.judge("synthetic evidence", Answer)


@pytest.mark.parametrize(
    "old,new",
    [
        ("--tools", "--allowedTools"),
        ("dontAsk", "bypassPermissions"),
        ('{"disableAllHooks":true}', "{}"),
        ('{"mcpServers":{}}', '{"mcpServers":{"foreign":{}}}'),
        ("--no-session-persistence", "--resume"),
    ],
)
def test_policy_overrides_cannot_weaken_worker_floor(old, new):
    data = judge_policy().model_dump(mode="json")
    data["worker_arguments"] = [new if flag == old else flag for flag in data["worker_arguments"]]
    dumps = json.dumps(data)
    with pytest.raises(ValidationError):
        JudgePolicy.model_validate_json(dumps)


def test_safe_details_keep_the_class_whole_numbers_and_a_schema_path_only():
    from anamnema.native_judge import safe_details

    canary = "private-canary-words"
    prompt = JudgePromptError(f"quoting {canary}", {"bytes": 9, "limit": 8})
    assert safe_details(prompt) == {"kind": "JudgePromptError", "bytes": 9, "limit": 8}
    odd = JudgePromptError(canary, {"bytes": "9", canary: 1, "limit": True})  # type: ignore[dict-item]
    assert safe_details(odd) == {"kind": "JudgePromptError"}
    assert safe_details(JudgeAnswerError(canary, "agreed (bool_type)")) == {
        "kind": "JudgeAnswerError",
        "at": "agreed (bool_type)",
    }
    assert safe_details(JudgeEnvelopeError(canary, f"x {canary}; y")) == {
        "kind": "JudgeEnvelopeError"
    }
    try:
        Answer.model_validate({"agreed": canary})
    except ValidationError as exc:
        assert safe_details(exc) == {"kind": "ValidationError", "at": "agreed (bool_type)"}
    assert safe_details(SetupError(canary)) == {"kind": "SetupError"}


def test_the_command_line_error_line_carries_safe_details(capsys, monkeypatch):
    from anamnema import cli

    def refused(_):
        raise JudgePromptError("quoting private-canary-words", {"bytes": 9, "limit": 8})

    monkeypatch.setattr(cli, "complete", refused)
    assert cli.main(["setup"]) == 2
    line = json.loads(capsys.readouterr().err.strip().splitlines()[-1])
    assert line["details"] == {"kind": "JudgePromptError", "bytes": 9, "limit": 8}
