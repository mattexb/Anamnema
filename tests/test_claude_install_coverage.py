"""Hook installer refusals: damaged receipt or settings, oversized files and a racing directory."""

import json
import os
from pathlib import Path

import pytest
from test_claude_install import FOREIGN, _bindings, _setup

from anamnema import claude_install
from anamnema.claude_install import ClaudeHookInstaller, HookReceipt, claude_hook_policy
from anamnema.setup_config import SetupError


def test_an_unreadable_hook_policy_is_a_setup_error(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="invalid Claude hook policy"):
        claude_hook_policy(tmp_path / "absent.json")


def test_settings_and_state_paths_must_be_absolute(tmp_path: Path) -> None:
    relative_settings = Path("settings.json")
    settings_policy = claude_hook_policy()
    with pytest.raises(SetupError, match="must be absolute"):
        ClaudeHookInstaller(relative_settings, tmp_path / "state", settings_policy)
    relative_state = Path("state")
    state_policy = claude_hook_policy()
    with pytest.raises(SetupError, match="must be absolute"):
        ClaudeHookInstaller(tmp_path / "settings.json", relative_state, state_policy)


def test_a_file_that_matches_neither_recorded_hook_set_is_left_for_repair(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    old, new, other = _bindings(tmp_path), _bindings(tmp_path, 900.0), _bindings(tmp_path, 700.0)
    installer.apply(other)
    before = settings.read_text(encoding="utf-8")
    receipt = HookReceipt(
        version=1, settings=str(settings), phase="writing", previous=old, desired=new
    )
    installer.receipt.write_text(receipt.model_dump_json(), encoding="utf-8")
    with pytest.raises(SetupError, match="neither recorded hook set"):
        installer.apply(new)
    assert settings.read_text(encoding="utf-8") == before


def test_a_receipt_that_is_not_a_receipt_is_refused(tmp_path: Path) -> None:
    installer, _ = _setup(tmp_path)
    installer.apply(_bindings(tmp_path))
    installer.receipt.write_text(json.dumps({"version": 2}), encoding="utf-8")
    with pytest.raises(SetupError, match="receipt is invalid"):
        installer.remove()


def test_a_receipt_over_the_configured_bound_is_not_written(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    small = claude_hook_policy().model_copy(update={"max_receipt_bytes": 10})
    installer = ClaudeHookInstaller(settings, tmp_path / "state", small)
    bindings = _bindings(tmp_path)
    with pytest.raises(SetupError, match="receipt exceeds configured bound"):
        installer.apply(bindings)
    assert not installer.receipt.exists()


@pytest.mark.parametrize("make", [os.mkfifo, os.mkdir], ids=["fifo", "directory"])
def test_settings_that_are_not_a_regular_file_are_refused(tmp_path: Path, make) -> None:
    claude = tmp_path / "claude"
    claude.mkdir()
    make(claude / "settings.json")
    installer = ClaudeHookInstaller(
        claude / "settings.json", tmp_path / "state", claude_hook_policy()
    )
    directory_bindings = _bindings(tmp_path)
    with pytest.raises(SetupError, match="not a regular file"):
        installer.plan(directory_bindings)


def test_settings_over_the_configured_bound_are_refused(tmp_path: Path) -> None:
    _, settings = _setup(tmp_path)
    small = claude_hook_policy().model_copy(update={"max_settings_bytes": 8})
    installer = ClaudeHookInstaller(settings, tmp_path / "state", small)
    oversized_bindings = _bindings(tmp_path)
    with pytest.raises(SetupError, match="settings exceeds configured bound"):
        installer.plan(oversized_bindings)


def test_settings_that_are_not_a_json_object_are_refused_untouched(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    settings.write_text(json.dumps([FOREIGN]), encoding="utf-8")
    non_object_bindings = _bindings(tmp_path)
    with pytest.raises(SetupError, match="not a JSON object"):
        installer.apply(non_object_bindings)
    assert json.loads(settings.read_text(encoding="utf-8")) == [FOREIGN]


def test_a_settings_directory_that_appears_as_a_file_meanwhile_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tmp_path / "claude" / "settings.json"
    installer = ClaudeHookInstaller(settings, tmp_path / "state", claude_hook_policy())

    real = os.mkdir

    def raced(path: str | os.PathLike[str], mode: int = 0o777) -> None:
        if Path(path) != settings.parent:
            real(path, mode)
            return
        Path(path).write_text("someone else's file", encoding="utf-8")
        raise FileExistsError(path)

    monkeypatch.setattr(claude_install.os, "mkdir", raced)
    raced_bindings = _bindings(tmp_path)
    with pytest.raises(SetupError, match="directory is not a directory"):
        installer.apply(raced_bindings)
    assert (tmp_path / "claude").read_text(encoding="utf-8") == "someone else's file"


def test_removing_an_empty_registration_changes_no_settings(tmp_path: Path) -> None:
    installer, settings = _setup(tmp_path)
    before = settings.read_text(encoding="utf-8")
    installer.apply(())
    assert installer.remove() == {"removed": 0, "read_rules_removed": 0}
    assert settings.read_text(encoding="utf-8") == before
    assert not installer.receipt.exists()
