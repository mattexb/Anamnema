"""The install command's status and profile modes, and the profile file's own refusals."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from test_installation import installation as installation
from test_runtime_install import installer as installer

from anamnema.archive_models import digest
from anamnema.batch_journal import BatchJournal
from anamnema.batch_models import BatchPlan, batch_policy
from anamnema.cli import _parser
from anamnema.install_cli import run_install
from anamnema.install_profile import install_profile
from anamnema.setup_config import SetupError


def test_status_reads_a_saved_journal_without_any_live_check(tmp_path: Path) -> None:
    source = tmp_path / "prepared.jsonl"
    source.write_bytes(b"synthetic immutable prepared input\n")
    plan = BatchPlan(
        instance="fixture",
        session="session",
        input_path=source,
        input_digest=hashlib.sha256(source.read_bytes()).hexdigest(),
        profile_digest=digest("synthetic deployment"),
        stages=("import", "process"),
    )
    journal = BatchJournal(tmp_path / "jobs", plan, batch_policy())
    with journal.worker() as work:
        assert work.begin() == "import"
        work.succeed("import", {"verified": 2})
    args = _parser().parse_args(
        [
            "install",
            "--status",
            plan.identity,
            "--state-root",
            str(tmp_path),
            "--instance",
            "fixture",
        ]
    )
    shown = run_install(args)
    assert shown["mode"] == "status"
    assert shown["job"] == plan.identity
    assert shown["journal_complete"] is False
    assert shown["live_health_checked"] is False
    assert [stage["name"] for stage in shown["stages"]] == ["import", "process"]


def test_a_profile_is_never_mixed_with_status_overrides(installation: Any) -> None:
    args = _parser().parse_args(
        ["install", "--profile", str(installation.profile_path), "--instance", "other"]
    )
    with pytest.raises(SetupError, match="come from its profile"):
        run_install(args)


def test_without_apply_the_profile_is_only_planned(installation: Any) -> None:
    args = _parser().parse_args(["install", "--profile", str(installation.profile_path)])
    report = run_install(args)
    assert report["mode"] == "dry-run"
    assert report["complete"] is False
    assert not installation.profile.state_root.exists()


def test_apply_hands_its_consent_and_stop_point_to_the_installer(
    installation: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    class Recorder:
        def __init__(self, profile: Any, path: Path) -> None:
            seen["path"] = path

        def apply(self, *, allow_downloads: bool, through: str) -> dict[str, Any]:
            seen.update(allow_downloads=allow_downloads, through=through)
            return {"complete": False}

    monkeypatch.setattr(
        "anamnema.install_cli.prepared",
        lambda path, *, apply: (Recorder(None, path), {"profile.json": ["nightly_file"]}),
    )
    args = _parser().parse_args(
        [
            "install",
            "--profile",
            str(installation.profile_path),
            "--apply",
            "--allow-downloads",
            "--through",
            "services",
        ]
    )
    assert run_install(args) == {"complete": False, "renamed": {"profile.json": ["nightly_file"]}}
    assert seen == {
        "path": installation.profile_path,
        "allow_downloads": True,
        "through": "services",
    }


def test_an_interrupted_service_install_is_undone_from_the_command_line(
    installation: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The errors name this command; before it existed they named a method nobody could call."""

    class Units:
        def rollback(self) -> dict[str, Any]:
            return {"rolled_back": True, "active": True, "units": 2}

    class Installer:
        def __init__(self, profile: Any, path: Path) -> None:
            self.application_units = Units()

    def prepared(path: Path, *, apply: bool) -> tuple[Installer, dict[str, list[str]]]:
        assert apply is False, "a rollback renames nothing"
        return Installer(None, path), {}

    monkeypatch.setattr("anamnema.install_cli.prepared", prepared)
    args = _parser().parse_args(
        ["install", "--profile", str(installation.profile_path), "--rollback-services"]
    )
    assert run_install(args) == {
        "mode": "rollback-services",
        "rolled_back": True,
        "active": True,
        "units": 2,
    }


def test_a_profile_file_is_read_and_validated(installation: Any, tmp_path: Path) -> None:
    loaded = install_profile(installation.profile_path)
    assert loaded.instance == "fixture"
    assert loaded.state_root == installation.profile.state_root


def test_a_profile_that_cannot_be_read_or_is_too_large_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="cannot be read or validated"):
        install_profile(tmp_path / "absent.json")
    oversize = tmp_path / "oversize.json"
    oversize.write_bytes(b" " * 1048577)
    with pytest.raises(SetupError, match="exceeds bootstrap read bound"):
        install_profile(oversize)
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match="cannot be read or validated"):
        install_profile(invalid)


def test_a_profile_larger_than_its_own_bound_is_refused(installation: Any, tmp_path: Path) -> None:
    data = json.loads(installation.profile.model_dump_json())
    bounded = tmp_path / "bounded.json"
    bounded.write_text(json.dumps({**data, "max_profile_bytes": 100}), encoding="utf-8")
    with pytest.raises(SetupError, match="exceeds its configured read bound"):
        install_profile(bounded)


def test_an_owner_mismatch_or_a_root_state_folder_is_refused(
    installation: Any, tmp_path: Path
) -> None:
    data = json.loads(installation.profile.model_dump_json())
    for changes in ({"instance": "another"}, {"state_root": "/"}):
        path = tmp_path / "profile.json"
        path.write_text(json.dumps({**data, **changes}), encoding="utf-8")
        with pytest.raises(SetupError, match="cannot be read or validated"):
            install_profile(path)
