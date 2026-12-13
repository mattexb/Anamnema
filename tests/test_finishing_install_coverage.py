"""FinishingPass timer policy refusals, an interrupted removal, and a service manager that fails."""

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_finishing_install import _bodies, _calls
from test_finishing_install import installer as installer

from anamnema.finishing_install import (
    FinishingInstaller,
    FinishingTimerPolicy,
    finishing_timer_policy,
)
from anamnema.setup_config import SetupError


def test_a_timer_calendar_over_two_lines_is_refused() -> None:
    data = json.loads(finishing_timer_policy().model_dump_json())
    calendar_json = json.dumps({**data, "on_calendar": "daily\nExecStart=/bin/true"})
    with pytest.raises(ValidationError, match="timer calendar must be one line"):
        FinishingTimerPolicy.model_validate_json(calendar_json)


def test_a_policy_file_that_is_missing_or_invalid_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="invalid finishing-chain timer policy"):
        finishing_timer_policy(tmp_path / "absent.json")
    invalid = tmp_path / "policy.json"
    invalid.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match="invalid finishing-chain timer policy"):
        finishing_timer_policy(invalid)
    data = json.loads(finishing_timer_policy().model_dump_json())
    invalid.write_text(json.dumps({**data, "command_seconds": 5.0}), encoding="utf-8")
    assert finishing_timer_policy(invalid).command_seconds == 5.0


def test_relative_installer_paths_are_refused(tmp_path: Path) -> None:
    for units, state, manager in (
        (Path("units"), tmp_path, tmp_path / "systemctl"),
        (tmp_path, Path("state"), tmp_path / "systemctl"),
        (tmp_path, tmp_path, Path("systemctl")),
    ):
        timer_policy = finishing_timer_policy()
        with pytest.raises(SetupError, match="paths must be absolute"):
            FinishingInstaller(units, state, manager, timer_policy)


def test_a_new_apply_finishes_an_interrupted_removal_first(
    installer: FinishingInstaller, tmp_path: Path
) -> None:
    bodies = _bodies(tmp_path)
    installer.apply(bodies)
    (tmp_path / "fail").write_text("", encoding="utf-8")
    with pytest.raises(SetupError, match="refused"):
        installer.remove()
    assert json.loads(installer.receipt.read_text(encoding="utf-8"))["phase"] == "removing"
    (tmp_path / "fail").unlink()
    before = len(_calls(tmp_path))
    assert installer.apply(bodies)["changed"] is True
    calls = _calls(tmp_path)[before:]
    assert calls[0] == ["--user", "disable", "--now", "anamnema-finish.timer"]
    assert calls[-1] == ["--user", "enable", "--now", "anamnema-finish.timer"]
    assert json.loads(installer.receipt.read_text(encoding="utf-8"))["phase"] == "active"


def test_renamed_units_retire_the_old_timer_before_the_new_one_starts(
    installer: FinishingInstaller, tmp_path: Path
) -> None:
    """0.2.0 installed anamnema-nightly.*; the next apply disables and deletes those first."""
    old = {"anamnema-nightly.service": "[Service]\n", "anamnema-nightly.timer": "[Timer]\n"}
    installer.apply(old)
    before = len(_calls(tmp_path))
    renamed = _bodies(tmp_path)
    assert installer.apply(renamed) == {"changed": True, "units": sorted(renamed)}
    calls = _calls(tmp_path)[before:]
    assert calls[0] == ["--user", "disable", "--now", "anamnema-nightly.timer"]
    assert calls[1] == ["--user", "clean", "--what=state", "anamnema-nightly.timer"]
    assert calls[2] == ["--user", "stop", "anamnema-nightly.service"]
    assert calls[-1] == ["--user", "enable", "--now", "anamnema-finish.timer"]
    assert not (tmp_path / "units" / "anamnema-nightly.timer").exists()
    assert not (tmp_path / "units" / "anamnema-nightly.service").exists()
    assert sorted(json.loads(installer.receipt.read_text(encoding="utf-8"))["units"]) == sorted(
        renamed
    )


def test_removal_skips_the_manager_for_units_already_deleted_by_hand(
    installer: FinishingInstaller, tmp_path: Path
) -> None:
    installer.apply(_bodies(tmp_path))
    for unit in (tmp_path / "units").iterdir():
        unit.unlink()
    before = len(_calls(tmp_path))
    assert installer.remove() == {"removed": 2}
    assert _calls(tmp_path)[before:] == [["--user", "daemon-reload"]]


def test_a_receipt_that_is_not_ours_is_refused(
    installer: FinishingInstaller, tmp_path: Path
) -> None:
    installer.apply(_bodies(tmp_path))
    installer.receipt.write_text('{"version": 2}', encoding="utf-8")
    receipt_bodies = _bodies(tmp_path)
    with pytest.raises(SetupError, match="receipt is invalid"):
        installer.plan(receipt_bodies)


def test_a_service_manager_that_is_missing_or_hangs_is_a_retryable_error(tmp_path: Path) -> None:
    policy = finishing_timer_policy().model_copy(update={"command_seconds": 0.3})
    bodies = _bodies(tmp_path)
    missing = FinishingInstaller(
        tmp_path / "units-a", tmp_path / "state-a", tmp_path / "no-such-systemctl", policy
    )
    with pytest.raises(SetupError, match="failed or timed out"):
        missing.apply(bodies)
    hanging = tmp_path / "hanging-systemctl"
    hanging.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(30)\n", encoding="utf-8")
    hanging.chmod(0o700)
    slow = FinishingInstaller(tmp_path / "units-b", tmp_path / "state-b", hanging, policy)
    with pytest.raises(SetupError, match="failed or timed out"):
        slow.apply(bodies)


def test_the_timer_is_never_installed_as_root(
    installer: FinishingInstaller, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("anamnema.finishing_install.os.getuid", lambda: 0)
    root_bodies = _bodies(tmp_path)
    with pytest.raises(SetupError, match="must not be installed as root"):
        installer.apply(root_bodies)
    assert not (tmp_path / "state").exists()
    assert not (tmp_path / "calls").exists()


def test_a_receipt_removed_by_another_run_before_the_lock_removes_nothing(
    installer: FinishingInstaller, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    installer.apply(_bodies(tmp_path))
    real_locked = installer.files.locked

    @contextmanager
    def racing(path: Path) -> Iterator[None]:
        # Another run finished the removal between the existence check and the lock.
        installer.receipt.unlink()
        with real_locked(path):
            yield

    monkeypatch.setattr(installer.files, "locked", racing)
    assert installer.remove() == {"removed": 0}


def test_a_foreign_unit_under_the_new_name_is_refused_while_the_old_chain_still_works(
    installer: FinishingInstaller, tmp_path: Path
) -> None:
    old = {"anamnema-nightly.service": "[Service]\n", "anamnema-nightly.timer": "[Timer]\n"}
    installer.apply(old)
    (tmp_path / "units" / "anamnema-finish.timer").write_text("[Timer]\nforeign\n")
    before = len(_calls(tmp_path))
    with pytest.raises(SetupError, match="did not write"):
        installer.apply(_bodies(tmp_path))
    assert len(_calls(tmp_path)) == before
    assert (tmp_path / "units" / "anamnema-nightly.timer").exists()
    assert json.loads(installer.receipt.read_text(encoding="utf-8"))["phase"] == "active"
