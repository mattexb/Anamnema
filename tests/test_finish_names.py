"""The finishing pass's 0.2.0 names are renamed once, on apply; nothing else reads them."""

import json
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from test_finishing import Recorder, _config
from test_finishing import owner as owner
from test_finishing_install import _bodies, _calls
from test_installation import installation as installation
from test_runtime_install import installer as installer

from anamnema import cli
from anamnema.finish_names import PROFILE_NAMES, RECALL_NAMES, pending, read_named, rewrite
from anamnema.finishing import FinishingPass
from anamnema.finishing_install import FinishingInstaller, finishing_timer_policy
from anamnema.install_profile import install_profile
from anamnema.installation import NativeInstaller, prepared
from anamnema.private_files import PrivateStateBusy
from anamnema.recall_hook import recall_deployment
from anamnema.setup_config import SetupError
from anamnema.uninstall_cli import run_uninstall

LIMIT = 1048576


@pytest.fixture
def legacy(installation: NativeInstaller) -> Iterator[NativeInstaller]:
    """The fixture installation with its profile and recall deployment in 0.2.0 names."""
    path = installation.profile_path
    data = json.loads(path.read_text(encoding="utf-8"))
    data["nightly_file"] = data.pop("finish_file")
    path.write_text(json.dumps(data), encoding="utf-8")
    recall = installation.profile.recall_deployment_file
    deployment = json.loads(recall.read_text(encoding="utf-8"))
    deployment["nightly_config"] = str(installation.profile.finish_file)
    deployment.pop("finish_config", None)
    recall.write_text(json.dumps(deployment), encoding="utf-8")
    yield installation


def _held(path: Path) -> subprocess.Popen[str]:
    """Another process holding the advisory lock at ``path`` until its stdin closes."""
    holder = subprocess.Popen(  # noqa: S603 - this interpreter, a fixed program
        [
            sys.executable,
            "-c",
            "import fcntl, os, sys\n"
            f"d = os.open({str(path)!r}, os.O_CREAT | os.O_RDWR, 0o600)\n"
            "fcntl.flock(d, fcntl.LOCK_EX)\n"
            "print('held', flush=True)\n"
            "sys.stdin.read()\n",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout is not None and holder.stdout.readline() == "held\n"
    return holder


def _release(holder: subprocess.Popen[str]) -> None:
    assert holder.stdin is not None
    holder.stdin.close()
    holder.wait(timeout=10)


def test_an_old_profile_name_is_refused_with_the_command_that_renames_it(
    legacy: NativeInstaller,
) -> None:
    with pytest.raises(SetupError, match="install --apply"):
        install_profile(legacy.profile_path)
    assert install_profile(legacy.profile_path, migrate=True).finish_file == (
        legacy.profile.finish_file
    )


def test_an_old_recall_name_is_refused_with_the_command_that_renames_it(
    legacy: NativeInstaller,
) -> None:
    recall = legacy.profile.recall_deployment_file
    with pytest.raises(SetupError, match="install --apply"):
        recall_deployment(recall)
    assert recall_deployment(recall, migrate=True).finish_config == legacy.profile.finish_file


def test_both_names_with_different_values_are_refused_and_nothing_is_written(
    tmp_path: Path,
) -> None:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"nightly_file": "/a.json", "finish_file": "/b.json"}))
    before = path.read_bytes()
    with pytest.raises(SetupError, match="different values"):
        rewrite(path, PROFILE_NAMES, LIMIT)
    with pytest.raises(SetupError, match="different values"):
        read_named(before, PROFILE_NAMES, "installation profile", migrate=True)
    assert path.read_bytes() == before


def test_a_rename_keeps_order_value_and_mode_and_a_second_run_changes_nothing(
    tmp_path: Path,
) -> None:
    path = tmp_path / "recall.json"
    path.write_text(json.dumps({"instance": "main", "nightly_config": "/f.json", "cwd": "/w"}))
    path.chmod(0o640)
    assert rewrite(path, RECALL_NAMES, LIMIT) == ("nightly_config",)
    assert list(json.loads(path.read_text())) == ["instance", "finish_config", "cwd"]
    assert json.loads(path.read_text())["finish_config"] == "/f.json"
    assert path.stat().st_mode & 0o777 == 0o640
    after = path.read_bytes()
    assert rewrite(path, RECALL_NAMES, LIMIT) == ()
    assert path.read_bytes() == after


def test_the_same_value_under_both_names_is_kept_once(tmp_path: Path) -> None:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"nightly_file": "/a.json", "finish_file": "/a.json"}))
    assert rewrite(path, PROFILE_NAMES, LIMIT) == ("nightly_file",)
    assert json.loads(path.read_text()) == {"finish_file": "/a.json"}


def test_a_dry_run_writes_nothing_and_says_what_apply_renames(legacy: NativeInstaller) -> None:
    profile, recall = legacy.profile_path, legacy.profile.recall_deployment_file
    before = profile.read_bytes(), recall.read_bytes()
    _, renames = prepared(profile, apply=False)
    assert renames == {str(profile): ["nightly_file"], str(recall): ["nightly_config"]}
    assert (profile.read_bytes(), recall.read_bytes()) == before


def test_apply_renames_every_file_once_before_anything_else(legacy: NativeInstaller) -> None:
    profile, recall = legacy.profile_path, legacy.profile.recall_deployment_file
    installer_now, renames = prepared(profile, apply=True)
    assert set(renames) == {str(profile), str(recall)}
    assert "nightly_file" not in json.loads(profile.read_text())
    assert "nightly_config" not in json.loads(recall.read_text())
    assert installer_now.profile.finish_file == legacy.profile.finish_file
    assert prepared(profile, apply=True)[1] == {}


def test_a_conflict_in_the_recall_file_stops_before_the_profile_is_written(
    legacy: NativeInstaller,
) -> None:
    profile, recall = legacy.profile_path, legacy.profile.recall_deployment_file
    deployment = json.loads(recall.read_text())
    deployment["finish_config"] = "/elsewhere.json"
    recall.write_text(json.dumps(deployment))
    before = profile.read_bytes(), recall.read_bytes()
    with pytest.raises(SetupError, match="different values"):
        prepared(profile, apply=True)
    assert (profile.read_bytes(), recall.read_bytes()) == before


def test_the_old_command_and_option_are_gone() -> None:
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["nightly", "--finish-config", "/f.json"])
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["finish", "--nightly-config", "/f.json"])
    with pytest.raises(SystemExit):
        cli._parser().parse_args(["rebuild-session", "--nightly-config", "/f.json"])


def _legacy_receipt(tmp_path: Path) -> FinishingInstaller:
    """An installer whose state holds the 0.2.0 receipt of an active timer, over a recording
    service manager that fails while ``fail`` exists."""
    manager = tmp_path / "fixture-systemctl"
    manager.write_text(
        f"#!{sys.executable}\n"
        "import json, pathlib, sys\n"
        "root = pathlib.Path(__file__).parent\n"
        "with (root / 'calls').open('a') as out:\n"
        "    out.write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "raise SystemExit(int((root / 'fail').exists()))\n",
        encoding="utf-8",
    )
    manager.chmod(0o700)
    first, timer = (
        FinishingInstaller(
            tmp_path / "units", tmp_path / "state", manager, finishing_timer_policy()
        )
        for _ in range(2)
    )
    first.apply(_bodies(tmp_path))
    first.receipt.rename(first.legacy)
    (tmp_path / "calls").unlink()
    return timer


def test_a_legacy_receipt_is_renamed_and_owns_the_one_timer(tmp_path: Path) -> None:
    timer = _legacy_receipt(tmp_path)
    assert timer.plan(_bodies(tmp_path)) == {
        "changed": False,
        "units": ["anamnema-finish.service", "anamnema-finish.timer"],
        "renames_receipt": True,
    }
    assert timer.legacy.exists() and not timer.receipt.exists()
    assert timer.apply(_bodies(tmp_path))["changed"] is False
    assert not timer.legacy.exists() and timer.receipt.exists()
    assert _calls(tmp_path) == []
    assert timer.apply(_bodies(tmp_path))["changed"] is False
    assert timer.remove() == {"removed": 2}
    assert sorted(p.name for p in (tmp_path / "units").iterdir()) == []
    assert not timer.receipt.exists() and not timer.legacy.exists()


def test_an_interrupted_move_is_finished_by_the_retry_with_one_timer(tmp_path: Path) -> None:
    timer = _legacy_receipt(tmp_path)
    changed = {**_bodies(tmp_path, on_calendar="*-*-* 01:00:00")}
    (tmp_path / "fail").touch()
    with pytest.raises(SetupError):
        timer.apply(changed)
    assert not timer.legacy.exists() and timer.receipt.exists()
    (tmp_path / "fail").unlink()
    assert timer.apply(changed)["changed"] is True
    enables = [call for call in _calls(tmp_path) if call[1] == "enable"]
    assert enables[-1] == ["--user", "enable", "--now", "anamnema-finish.timer"]
    assert sorted(p.name for p in (tmp_path / "units").iterdir()) == [
        "anamnema-finish.service",
        "anamnema-finish.timer",
    ]


def test_a_receipt_left_under_both_names_is_kept_once_when_equal(tmp_path: Path) -> None:
    timer = _legacy_receipt(tmp_path)
    timer.receipt.write_bytes(timer.legacy.read_bytes())
    timer.receipt.chmod(0o600)
    assert timer.apply(_bodies(tmp_path))["changed"] is False
    assert not timer.legacy.exists()


def test_receipts_that_disagree_are_refused_before_any_unit_changes(tmp_path: Path) -> None:
    timer = _legacy_receipt(tmp_path)
    timer.receipt.write_text('{"version": 1, "phase": "active", "units": {}}')
    timer.receipt.chmod(0o600)
    with pytest.raises(SetupError, match="exist and differ"):
        timer.plan(_bodies(tmp_path))
    with pytest.raises(SetupError, match="exist and differ"):
        timer.apply(_bodies(tmp_path))
    assert timer.legacy.exists()
    assert _calls(tmp_path) == []


def test_an_older_installer_holding_the_lock_keeps_this_one_out(tmp_path: Path) -> None:
    timer = _legacy_receipt(tmp_path)
    holder = _held(timer.lock)
    try:
        with pytest.raises(PrivateStateBusy):
            timer.apply(_bodies(tmp_path))
        assert timer.legacy.exists() and not timer.receipt.exists()
    finally:
        _release(holder)


def test_a_pass_held_by_another_process_under_the_old_lock_name_starts_no_second(
    graph: Any, owner: str, tmp_path: Path
) -> None:
    config = _config(tmp_path, owner)
    config.state_directory.mkdir(mode=0o700)
    holder = _held(config.state_directory / ".nightly.lock")
    try:
        with pytest.raises(PrivateStateBusy):
            FinishingPass(config, graph, Recorder()).run()
        with pytest.raises(PrivateStateBusy):
            with FinishingPass(config, None).locked():
                pass
    finally:
        _release(holder)


def test_text_that_is_not_a_json_object_is_left_to_its_own_validation(tmp_path: Path) -> None:
    assert read_named(b"not json", PROFILE_NAMES, "profile", migrate=False) == b"not json"
    assert read_named(b"[1]", PROFILE_NAMES, "profile", migrate=False) == b"[1]"
    path = tmp_path / "broken.json"
    path.write_text("not json")
    with pytest.raises(SetupError, match="not JSON; its 0.2.0 names were not checked"):
        pending(path, PROFILE_NAMES, LIMIT)
    with pytest.raises(SetupError, match="not JSON; its 0.2.0 names were not renamed"):
        rewrite(path, PROFILE_NAMES, LIMIT)


def test_a_file_missing_too_large_or_unwritable_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="cannot be read"):
        pending(tmp_path / "absent.json", PROFILE_NAMES, LIMIT)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"nightly_file": "/a.json"}))
    with pytest.raises(SetupError, match="exceeds its read bound"):
        rewrite(path, PROFILE_NAMES, 4)
    tmp_path.chmod(0o500)
    try:
        with pytest.raises(SetupError, match="could not be rewritten; nothing was renamed"):
            rewrite(path, PROFILE_NAMES, LIMIT)
    finally:
        tmp_path.chmod(0o700)
    assert json.loads(path.read_text()) == {"nightly_file": "/a.json"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["profile.json"]


def test_a_scratch_file_already_there_is_never_touched(tmp_path: Path) -> None:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"nightly_file": "/a.json"}))
    for name in (".profile.json.rename", ".profile.json.x.rename"):
        (tmp_path / name).write_text("someone else's")
    assert rewrite(path, PROFILE_NAMES, LIMIT) == ("nightly_file",)
    for name in (".profile.json.rename", ".profile.json.x.rename"):
        assert (tmp_path / name).read_text() == "someone else's"
    assert len(list(tmp_path.iterdir())) == 3


def test_a_failed_write_removes_only_its_own_temporary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"nightly_file": "/a.json"}))
    other = tmp_path / ".profile.json.other.rename"
    other.write_text("someone else's")

    def refuse(*_: object) -> None:
        raise OSError("replace refused")

    monkeypatch.setattr("anamnema.finish_names.os.replace", refuse)
    with pytest.raises(SetupError, match="nothing was renamed"):
        rewrite(path, PROFILE_NAMES, LIMIT)
    assert json.loads(path.read_text()) == {"nightly_file": "/a.json"}
    assert sorted(p.name for p in tmp_path.iterdir()) == [other.name, "profile.json"]


def test_a_failure_after_the_replace_says_the_file_was_renamed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"nightly_file": "/a.json"}))

    monkeypatch.setattr(
        "anamnema.finish_names.sync_directory",
        Mock(side_effect=OSError("directory fsync failed")),
    )
    with pytest.raises(SetupError, match="was renamed, but") as refused:
        rewrite(path, PROFILE_NAMES, LIMIT)
    assert "nothing was renamed" not in str(refused.value)
    assert json.loads(path.read_text()) == {"finish_file": "/a.json"}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["profile.json"]


def test_a_dry_run_names_the_receipt_it_would_rename(legacy: NativeInstaller) -> None:
    timer = legacy.timer
    timer.state.mkdir(parents=True, mode=0o700)
    timer.legacy.write_text('{"version": 1, "phase": "active", "units": {}}')
    timer.legacy.chmod(0o600)
    _, renames = prepared(legacy.profile_path, apply=False)
    assert renames[str(timer.legacy)] == ["finish_units.json"]
    assert timer.legacy.exists() and not timer.receipt.exists()


def test_uninstall_reports_what_it_renamed(
    legacy: NativeInstaller, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Uninstaller:
        def __init__(self, installer: object) -> None:
            pass

        def plan(self) -> dict[str, object]:
            return {"mode": "dry-run"}

        def apply(self) -> dict[str, object]:
            return {"mode": "apply"}

    monkeypatch.setattr("anamnema.uninstall_cli.NativeUninstaller", Uninstaller)
    monkeypatch.setattr("anamnema.uninstall_cli.manifest_path", lambda: Path("/nonexistent"))
    path = str(legacy.profile_path)
    dry = cli._parser().parse_args(["uninstall", "--profile", path])
    assert run_uninstall(dry)["renames"][path] == ["nightly_file"]
    done = run_uninstall(cli._parser().parse_args(["uninstall", "--profile", path, "--apply"]))
    assert done == {
        "mode": "apply",
        "renamed": {
            path: ["nightly_file"],
            **{str(legacy.profile.recall_deployment_file): ["nightly_config"]},
        },
    }
