"""``anamnema config``: show, set and reset the settings in effect; refuse what cannot be right."""

import json

from anamnema import settings_files
from anamnema.cli import main


def _run(capsys, *argv):
    code = main(["config", *argv])
    captured = capsys.readouterr()
    return code, (json.loads(captured.out) if captured.out else json.loads(captured.err))


def test_show_lists_every_setting_and_where_it_comes_from(capsys, own_settings):
    code, answer = _run(capsys, "show")
    assert code == 0
    assert answer["folder"] == str(own_settings)
    assert answer["settings"]["briefing.json"] == "shipped default"
    assert "notes_prompt.txt" in answer["settings"]


def test_show_one_setting_prints_the_value_in_effect(capsys):
    code, answer = _run(capsys, "show", "briefing.json")
    assert code == 0
    assert answer["value"]["context_tokens"] == 200000
    _code, prompt = _run(capsys, "show", "notes_prompt.txt")
    assert "{slice}" in prompt["value"]


def test_set_changes_one_key_and_keeps_the_others(capsys):
    assert _run(capsys, "set", "action_hook.json", "retry_seconds", "12")[0] == 0
    code, answer = _run(capsys, "set", "action_hook.json", "foreground_gate.enabled", "false")
    assert code == 0
    assert answer["key"] == "foreground_gate.enabled"
    hook = json.loads(settings_files.text("action_hook.json"))
    assert hook["retry_seconds"] == 12
    assert hook["foreground_gate"]["enabled"] is False
    _code, shown = _run(capsys, "show")
    assert shown["settings"]["action_hook.json"].endswith("action_hook.json")


def test_text_values_and_lists_keep_their_kind(capsys):
    assert _run(capsys, "set", "notes.json", "names.owner", "Robin")[0] == 0
    assert json.loads(settings_files.text("notes.json"))["names"]["owner"] == "Robin"
    assert _run(capsys, "set", "action_hook.json", "skip_tools", '["Read"]')[0] == 0
    assert _run(capsys, "set", "action_hook.json", "foreground_gate", '{"enabled": true}')[0] == 0


def test_set_refuses_unknown_keys_wrong_kinds_and_unknown_settings(capsys):
    code, error = _run(capsys, "set", "briefing.json", "context_token", "5")
    assert code == 2
    assert "no key context_token" in error["error"]
    code, error = _run(capsys, "set", "briefing.json", "context_tokens", "large")
    assert "takes a number, not a text" in error["error"]
    code, error = _run(capsys, "set", "briefing.json", "context_tokens.inner", "5")
    assert "no key" in error["error"]
    code, error = _run(capsys, "set", "action_hook.json", "foreground_gate", "[1]")
    assert "takes a object, not a list" in error["error"]
    code, error = _run(capsys, "set", "nothing.json", "a", "1")
    assert "no setting nothing.json" in error["error"]
    code, error = _run(capsys, "show", "nothing.json")
    assert "no setting nothing.json" in error["error"]
    code, error = _run(capsys, "set", "briefing.json", "context_tokens")
    assert "set by key and value" in error["error"]
    assert settings_files.source("briefing.json") is None


def test_a_prompt_is_set_from_a_file_and_reset(capsys, tmp_path):
    code, error = _run(capsys, "set", "notes_prompt.txt")
    assert "from a file" in error["error"]
    code, error = _run(capsys, "set", "notes_prompt.txt", "--file", str(tmp_path / "missing.txt"))
    assert "cannot read" in error["error"]
    text = tmp_path / "prompt.txt"
    text.write_text("my prompt {slice}\n", encoding="utf-8")
    assert _run(capsys, "set", "notes_prompt.txt", "--file", str(text))[0] == 0
    assert settings_files.text("notes_prompt.txt") == "my prompt {slice}\n"
    code, answer = _run(capsys, "reset", "notes_prompt.txt")
    assert code == 0
    assert answer["backup"]
    assert settings_files.source("notes_prompt.txt") is None
    _code, again = _run(capsys, "reset", "notes_prompt.txt")
    assert again["backup"] is None
