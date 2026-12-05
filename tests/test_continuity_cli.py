"""Actual CLI envelopes with isolated configured state and synthetic native payloads."""

import io
import json

import pytest

from anamnema.cli import main
from anamnema.continuity_config import continuity_policy
from anamnema.substrates.claude_hooks import continuity_event


def args(tmp_path, action):
    identity = tmp_path / "identity.md"
    identity.write_text("Synthetic identity", encoding="utf-8")
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "instance": "example",
                "state_root": str(tmp_path / "managed"),
                "identity_files": [str(identity)],
            }
        ),
        encoding="utf-8",
    )
    return ["continuity", action, "--continuity-config", str(config)]


def test_cli_exact_ack_and_stop_hook_active_holds_debt_without_looping(
    tmp_path, monkeypatch, capsys
):
    start = args(tmp_path, "start")
    payload = {
        "session_id": "native-session",
        "hook_event_name": "SessionStart",
        "source": "startup",
    }
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main(start) == 0
    result = json.loads(capsys.readouterr().out)
    context = result["hookSpecificOutput"]["additionalContext"]
    policy = continuity_policy()
    journal = next((tmp_path / "managed").rglob(policy.state_file))
    held = json.loads(journal.read_text(encoding="utf-8"))
    token = held["reads"][0]["token"]
    assert token not in context
    stop = [*start[:1], "stop", *start[2:]]
    payload.update(hook_event_name="Stop", stop_hook_active=False, last_assistant_message="done")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main(stop) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["decision"] == "block"
    assert token not in result["reason"]
    # The turn already continued once for this block: end it, keep the debt for the next turn.
    payload["stop_hook_active"] = True
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main(stop) == 0
    result = json.loads(capsys.readouterr().out)
    assert "decision" not in result
    assert "still unread" in result["systemMessage"]
    assert json.loads(journal.read_text(encoding="utf-8"))["reads"][0]["token"] == token
    payload["last_assistant_message"] = policy.read_marker + " " + token
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main(stop) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {}
    assert "SUCCESS" in output.err


@pytest.mark.parametrize("raw", ["", "[]", "{", '{"hook_event_name":"Wrong"}'])
def test_cli_bad_stop_input_fails_closed_visibly(tmp_path, monkeypatch, capsys, raw):
    command = args(tmp_path, "stop")
    monkeypatch.setattr("sys.stdin", io.StringIO(raw))
    assert main(command) == 0
    output = capsys.readouterr()
    assert json.loads(output.out)["decision"] == "block"
    assert "ERROR" in output.err


@pytest.mark.parametrize("active", [None, "false", 0, 1, [], {}])
def test_native_stop_active_must_be_an_actual_boolean(active):
    payload = {
        "session_id": "session",
        "hook_event_name": "Stop",
        "last_assistant_message": "done",
        "stop_hook_active": active,
    }
    event_policy = continuity_policy()
    with pytest.raises(ValueError, match="boolean"):
        continuity_event(payload, "stop", event_policy)


def test_cli_snapshot_staging_is_not_precompact_or_model_execution(tmp_path, capsys):
    command = args(tmp_path, "snapshot")
    source = tmp_path / "snapshot.md"
    policy = continuity_policy()
    body = (
        f"{policy.snapshot_marker}\nInstance-ID: example\nSession-ID: session\n"
        "\nState: synthetic test."
    )
    source.write_text(body, encoding="utf-8")
    assert main([*command, "--session", "session", "--file", str(source)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["snapshot"]["applied"] is False
    assert source.read_text(encoding="utf-8") == body


def test_cli_missing_identity_start_warns_without_an_error_only_stop_gate(
    tmp_path, monkeypatch, capsys
):
    command = args(tmp_path, "start")
    (tmp_path / "identity.md").unlink()
    payload = {"session_id": "session", "hook_event_name": "SessionStart", "source": "startup"}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main(command) == 0
    output = capsys.readouterr()
    assert "unavailable" in json.loads(output.out)["hookSpecificOutput"]["additionalContext"]
    payload.update(hook_event_name="Stop", stop_hook_active=False, last_assistant_message="done")
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    assert main([command[0], "stop", *command[2:]]) == 0
    assert json.loads(capsys.readouterr().out) == {}


def test_cli_bounded_input_and_invalid_snapshot_are_not_silent(tmp_path, monkeypatch, capsys):
    command = args(tmp_path, "start")
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps({**continuity_policy().model_dump(mode="json"), "max_input_bytes": 8}),
        encoding="utf-8",
    )
    monkeypatch.setattr("sys.stdin", io.StringIO('{"large":"synthetic"}'))
    assert main([*command, "--continuity-policy", str(policy)]) == 0
    assert "bound" in json.loads(capsys.readouterr().out)["systemMessage"]
    command = args(tmp_path, "snapshot")
    source = tmp_path / "invalid.md"
    source.write_text("Not a snapshot", encoding="utf-8")
    assert main([*command, "--session", "session", "--file", str(source)]) == 2
    assert "ERROR" in capsys.readouterr().err


def test_cli_stop_error_after_a_block_ends_the_turn_visibly(tmp_path, monkeypatch, capsys):
    """A failing gate blocks once; with stop_hook_active it reports instead of looping."""
    stop = args(tmp_path, "stop")
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    payload = {
        "session_id": "native-session",
        "hook_event_name": "Stop",
        "stop_hook_active": False,
        "last_assistant_message": "done",
    }
    for active, key in ((False, "decision"), (True, "systemMessage")):
        payload["stop_hook_active"] = active
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
        assert main(stop) == 0
        result = json.loads(capsys.readouterr().out)
        assert set(result) == ({"decision", "reason"} if key == "decision" else {key})
        assert "continuity ERROR" in str(result)


@pytest.mark.parametrize("policy_kind", ["invalid", "unreadable"])
def test_cli_broken_policy_blocks_once_then_lets_the_retry_end(
    tmp_path, monkeypatch, capsys, policy_kind
):
    """The retry is read from Claude's own field, so a policy that cannot load never loops."""
    policy = tmp_path / "policy.json"
    if policy_kind == "invalid":
        policy.write_text("{}", encoding="utf-8")
    else:
        policy.mkdir()
    stop = [*args(tmp_path, "stop"), "--continuity-policy", str(policy)]
    payload = {
        "session_id": "native-session",
        "hook_event_name": "Stop",
        "last_assistant_message": "done",
    }
    for active, expected in ((False, {"decision", "reason"}), (True, {"systemMessage"})):
        payload["stop_hook_active"] = active
        monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
        assert main(stop) == 0
        result = json.loads(capsys.readouterr().out)
        assert set(result) == expected
        assert "continuity ERROR" in str(result)


def test_cli_input_over_the_native_ceiling_is_refused_before_any_policy(
    tmp_path, monkeypatch, capsys
):
    from anamnema.continuity_config import NATIVE_INPUT_CEILING_BYTES

    monkeypatch.setattr("anamnema.continuity_cli.NATIVE_INPUT_CEILING_BYTES", 8)
    monkeypatch.setattr("sys.stdin", io.StringIO('{"stop_hook_active": true}'))
    assert main(args(tmp_path, "stop")) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["decision"] == "block"
    assert "native input ceiling" in result["reason"]
    assert NATIVE_INPUT_CEILING_BYTES >= continuity_policy().max_input_bytes


def test_cli_unparseable_retry_input_counts_as_no_retry(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
    assert main(args(tmp_path, "stop")) == 0
    assert json.loads(capsys.readouterr().out)["decision"] == "block"
