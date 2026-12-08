"""Hook registration owns only its receipt's groups and survives an interrupted write."""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from anamnema.claude_install import (
    ClaudeHookInstaller,
    ContinuityHooks,
    HookReceipt,
    claude_hook_policy,
    continuity_bindings,
)
from anamnema.hook_merge import HookBinding
from anamnema.setup_config import SetupError

FOREIGN = {"hooks": [{"type": "command", "command": "foreign-tool", "timeout": 3}]}


def _bindings(tmp_path: Path, producer: float = 600.0) -> tuple[HookBinding, ...]:
    hooks = ContinuityHooks(
        executable=tmp_path / "bin" / "anamnema",
        continuity_config=tmp_path / "continuity.json",
        worker_config=tmp_path / "worker.json",
        producer_timeout_seconds=producer,
    )
    return continuity_bindings(hooks, claude_hook_policy())


def _setup(tmp_path: Path) -> tuple[ClaudeHookInstaller, Path]:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    settings.write_text(
        json.dumps({"model": "opus", "hooks": {"Stop": [FOREIGN]}}), encoding="utf-8"
    )
    settings.chmod(0o644)
    return ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy()), settings


def _read(settings: Path) -> dict[str, Any]:
    return json.loads(settings.read_text(encoding="utf-8"))


def test_bindings_name_each_event_and_outlast_the_snapshot_worker(tmp_path: Path) -> None:
    start, stop, precompact = _bindings(tmp_path)
    assert (start.event, stop.event, precompact.event) == ("SessionStart", "Stop", "PreCompact")
    assert start.command[1:3] == ("continuity", "start")
    assert "--worker-config" in precompact.command
    assert precompact.timeout_seconds == 600.0 + claude_hook_policy().precompact_margin_seconds
    executable = Path("anamnema")
    with pytest.raises(ValueError, match="absolute"):
        ContinuityHooks(
            executable=executable,
            continuity_config=tmp_path / "c.json",
            worker_config=tmp_path / "w.json",
            producer_timeout_seconds=1.0,
        )


def test_apply_keeps_foreign_settings_repeats_cleanly_and_remove_restores(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    desired = _bindings(tmp_path)
    assert installer.plan(desired)["changed"] is True
    assert installer.apply(desired) == {"changed": True, "hooks": 3, "read_rules": 0}
    document = _read(settings)
    assert document["model"] == "opus"
    assert document["hooks"]["Stop"][0] == FOREIGN
    assert len(document["hooks"]["Stop"]) == 2
    assert os.stat(settings).st_mode & 0o777 == 0o644
    assert installer.apply(desired) == {"changed": False, "hooks": 3, "read_rules": 0}
    upgraded = _bindings(tmp_path, producer=900.0)
    assert installer.apply(upgraded)["changed"] is True
    assert _read(settings)["hooks"]["PreCompact"][0]["hooks"][0]["timeout"] == 960.0
    assert installer.remove() == {"removed": 3, "read_rules_removed": 0}
    assert _read(settings) == {"model": "opus", "hooks": {"Stop": [FOREIGN]}}
    assert installer.remove() == {"removed": 0, "read_rules_removed": 0}


def test_an_edited_owned_hook_refuses_and_writes_nothing(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    installer.apply(_bindings(tmp_path))
    document = _read(settings)
    document["hooks"]["SessionStart"][0]["hooks"][0]["timeout"] = 1
    settings.write_text(json.dumps(document), encoding="utf-8")
    before = settings.read_bytes()
    edited_hook_bindings = _bindings(tmp_path, producer=900.0)
    with pytest.raises(SetupError, match="neither|changed"):
        installer.apply(edited_hook_bindings)
    assert settings.read_bytes() == before


@pytest.mark.parametrize("landed", [True, False])
def test_an_interrupted_write_resolves_to_the_set_the_file_holds(
    tmp_path: Path, landed: bool
) -> None:
    installer, settings = _setup(tmp_path)
    old = _bindings(tmp_path)
    new = _bindings(tmp_path, producer=900.0)
    installer.apply(old)
    if landed:
        installer.apply(new)
    receipt = HookReceipt(
        version=1, settings=str(settings), phase="writing", previous=old, desired=new
    )
    installer.receipt.write_text(receipt.model_dump_json(), encoding="utf-8")
    assert installer.apply(new)["changed"] is (not landed)
    assert installer.remove() == {"removed": 3, "read_rules_removed": 0}
    assert _read(settings) == {"model": "opus", "hooks": {"Stop": [FOREIGN]}}


def test_settings_changed_between_read_and_write_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    installer, settings = _setup(tmp_path)
    original = installer.files.save

    def racing(path: Path, data: bytes) -> None:
        original(path, data)
        if path == installer.receipt:  # the intent is journaled, then someone else writes
            settings.write_text(json.dumps({"model": "sonnet"}), encoding="utf-8")

    monkeypatch.setattr(installer.files, "save", racing)
    racing_bindings = _bindings(tmp_path)
    with pytest.raises(SetupError, match="changed during install"):
        installer.apply(racing_bindings)
    assert _read(settings) == {"model": "sonnet"}


def test_a_missing_settings_file_is_created_private_and_links_are_refused(
    tmp_path: Path,
) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path))
    assert os.stat(settings).st_mode & 0o777 == 0o600
    assert set(_read(settings)["hooks"]) == {"SessionStart", "Stop", "PreCompact"}
    linked = claude / "linked.json"
    linked.symlink_to(settings)
    target_3 = ClaudeHookInstaller(linked, tmp_path / "state2", claude_hook_policy())
    with pytest.raises(SetupError, match="symlink"):
        target_3.plan(())


def test_a_receipt_for_another_settings_file_or_bad_json_is_refused(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    installer.apply(_bindings(tmp_path))
    other = tmp_path / "claude" / "other.json"
    target_2 = ClaudeHookInstaller(other, tmp_path / "state", claude_hook_policy())
    with pytest.raises(SetupError, match="another settings file"):
        target_2.plan(())
    settings.write_text("{not json", encoding="utf-8")
    with pytest.raises(SetupError, match="not valid JSON"):
        installer.plan(())


def test_a_fresh_login_without_the_settings_directory_gets_one_private_level(
    tmp_path: Path,
) -> None:
    # Claude Code makes ~/.claude on its first run, so a fresh install had none.
    settings = tmp_path / "claude" / "settings.json"
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    assert installer.apply(_bindings(tmp_path))["changed"] is True
    assert os.stat(settings.parent).st_mode & 0o777 == 0o700
    assert set(_read(settings)["hooks"]) == {"SessionStart", "Stop", "PreCompact"}
    deep = tmp_path / "missing" / "claude" / "settings.json"
    target_1 = ClaudeHookInstaller(deep, tmp_path / "state3", claude_hook_policy())
    missing_directory_bindings = _bindings(tmp_path)
    with pytest.raises(SetupError, match="location does not exist"):
        target_1.apply(missing_directory_bindings)
    assert not (tmp_path / "missing").exists()
    blocked = tmp_path / "file-in-the-way"
    blocked.write_text("", encoding="utf-8")
    target = ClaudeHookInstaller(blocked / "settings.json", tmp_path / "s4", claude_hook_policy())
    blocked_directory_bindings = _bindings(tmp_path)
    with pytest.raises(SetupError, match="not a directory"):
        target.apply(blocked_directory_bindings)


def test_read_rules_land_with_the_hooks_and_leave_with_them(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    document = _read(settings)
    document["permissions"] = {"allow": ["Bash(git status)"]}
    settings.write_text(json.dumps(document), encoding="utf-8")
    rule = "Read(//var/lib/state/**)"
    planned = installer.plan(_bindings(tmp_path), (rule,))
    assert planned["changed"] is True
    assert planned["read_rules"] == [rule]
    assert installer.apply(_bindings(tmp_path), (rule,))["read_rules"] == 1
    assert _read(settings)["permissions"]["allow"] == ["Bash(git status)", rule]
    receipt = HookReceipt.model_validate_json(installer.receipt.read_bytes())
    assert receipt.desired_reads == (rule,)
    assert installer.apply(_bindings(tmp_path), (rule,))["changed"] is False
    assert installer.remove() == {"removed": 3, "read_rules_removed": 1}
    assert _read(settings)["permissions"] == {"allow": ["Bash(git status)"]}
    assert _read(settings)["hooks"] == {"Stop": [FOREIGN]}


def test_an_interrupted_write_takes_out_either_recorded_read_set(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    old, new = "Read(//old/**)", "Read(//new/**)"
    installer.apply(_bindings(tmp_path), (old,))
    document = _read(settings)
    document["permissions"]["allow"] = [new]
    settings.write_text(json.dumps(document), encoding="utf-8")
    receipt = HookReceipt.model_validate_json(installer.receipt.read_bytes())
    interrupted = receipt.model_copy(
        update={"phase": "writing", "previous_reads": (old,), "desired_reads": (new,)}
    )
    installer.receipt.write_text(interrupted.model_dump_json(), encoding="utf-8")
    assert installer.remove()["read_rules_removed"] == 2
    assert "permissions" not in _read(settings)


def test_a_receipt_written_before_read_rules_still_loads(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    installer.apply(_bindings(tmp_path))
    raw = json.loads(installer.receipt.read_text(encoding="utf-8"))
    raw.pop("previous_reads")
    raw.pop("desired_reads")
    installer.receipt.write_text(json.dumps(raw), encoding="utf-8")
    assert installer.remove() == {"removed": 3, "read_rules_removed": 0}
    assert "permissions" not in _read(settings)


def test_a_settings_file_the_install_created_goes_with_it(tmp_path: Path) -> None:
    """Uninstall deletes the file it made once only empty containers remain (VM test 0.3.0)."""
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path), ("Read(//state/**)",))
    assert settings.exists()
    installer.apply(_bindings(tmp_path), ("Read(//state/**)",))
    installer.remove()
    assert not settings.exists()


def test_a_created_settings_file_the_user_added_to_stays(tmp_path: Path) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path), ("Read(//state/**)",))
    document = _read(settings)
    document["model"] = "opus"
    document["permissions"]["deny"] = ["Bash(rm:*)"]
    settings.write_text(json.dumps(document), encoding="utf-8")
    installer.remove()
    assert _read(settings) == {"model": "opus", "permissions": {"deny": ["Bash(rm:*)"]}}


def test_a_settings_file_that_was_there_before_stays_even_when_emptied(tmp_path: Path) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    settings.write_text("{}", encoding="utf-8")
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path))
    installer.remove()
    assert settings.exists()


def test_a_created_settings_file_keeps_hooks_the_user_added(
    tmp_path: Path,
) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path))
    document = _read(settings)
    document["hooks"]["Stop"].append(FOREIGN)
    settings.write_text(json.dumps(document), encoding="utf-8")
    installer.remove()
    assert _read(settings) == {"hooks": {"Stop": [FOREIGN]}}


def test_an_edit_made_during_removal_is_never_deleted(tmp_path: Path) -> None:
    """Elian's review of e911326, finding 3: a write after the read is kept, not deleted."""
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path))
    journal = installer._journal  # pyright: ignore[reportPrivateUsage]

    def edit_then_journal(*args: Any) -> None:
        settings.write_text(json.dumps({"permissions": {"deny": ["Bash(rm:*)"]}}))
        journal(*args)

    installer._journal = edit_then_journal  # type: ignore[method-assign]
    with pytest.raises(SetupError, match="changed during uninstall; kept"):
        installer.remove()
    assert _read(settings) == {"permissions": {"deny": ["Bash(rm:*)"]}}
    assert installer.receipt.exists()


def test_a_file_written_after_the_move_keeps_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path))
    rename = os.rename

    def rename_then_write(source: Path, target: Path) -> None:
        rename(source, target)
        Path(target).write_text('{"model": "opus"}', encoding="utf-8")
        settings.write_text('{"model": "sonnet"}', encoding="utf-8")

    monkeypatch.setattr("anamnema.claude_install.os.rename", rename_then_write)
    with pytest.raises(SetupError, match="earlier file is kept at"):
        installer.remove()
    assert _read(settings) == {"model": "sonnet"}
    kept = [p for p in claude.iterdir() if p.name.startswith(".anamnema-removing-")]
    assert len(kept) == 1
    assert json.loads(kept[0].read_text(encoding="utf-8")) == {"model": "opus"}


def test_containers_added_to_an_existing_file_leave_with_the_hooks(tmp_path: Path) -> None:
    """The third clean VM test of 0.3.0: a settings file holding only env kept empty hooks and
    allow after uninstall; the containers the install added go when left empty."""
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    settings.write_text(json.dumps({"env": {"KEY": "value"}}), encoding="utf-8")
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path), ("Read(//state/**)",))
    installer.apply(_bindings(tmp_path), ("Read(//state/**)",))
    installer.remove()
    assert _read(settings) == {"env": {"KEY": "value"}}


def test_containers_that_were_there_before_stay_even_empty(tmp_path: Path) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    before = {"env": {"KEY": "value"}, "hooks": {}, "permissions": {"allow": []}}
    settings.write_text(json.dumps(before), encoding="utf-8")
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path), ("Read(//state/**)",))
    installer.remove()
    assert _read(settings) == before


def test_an_added_allow_goes_but_permissions_the_user_had_stay(tmp_path: Path) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    settings.write_text(json.dumps({"permissions": {"deny": ["Bash(rm:*)"]}}), encoding="utf-8")
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path), ("Read(//state/**)",))
    installer.remove()
    assert _read(settings) == {"permissions": {"deny": ["Bash(rm:*)"]}}


def test_a_receipt_without_recorded_containers_keeps_them(tmp_path: Path) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    settings.write_text(json.dumps({"env": {"KEY": "value"}}), encoding="utf-8")
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path))
    data = json.loads(installer.receipt.read_text(encoding="utf-8"))
    data.pop("created_containers")
    installer.receipt.write_text(json.dumps(data), encoding="utf-8")
    installer.remove()
    assert _read(settings) == {"env": {"KEY": "value"}, "hooks": {}}


def test_an_empty_permissions_the_user_had_stays_when_the_added_allow_goes(tmp_path: Path) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    settings = claude / "settings.json"
    settings.write_text(json.dumps({"permissions": {}}), encoding="utf-8")
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())
    installer.apply(_bindings(tmp_path), ("Read(//state/**)",))
    installer.remove()
    assert _read(settings) == {"permissions": {}}
