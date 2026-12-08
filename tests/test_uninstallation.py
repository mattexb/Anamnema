"""Uninstall removes, in reverse install order, only what receipts own, then the owned folders."""

import argparse
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_installation import installation as installation
from test_runtime_install import installer as installer

from anamnema import settings_files
from anamnema import uninstallation as uninstallation_module
from anamnema.cli import main
from anamnema.database_install import Ran
from anamnema.install_profile import InstallProfile
from anamnema.setup_config import SetupError
from anamnema.uninstall_cli import run_uninstall
from anamnema.uninstallation import Manifest, NativeUninstaller


class Log:
    def __init__(self) -> None:
        self.steps: list[str] = []


class Remover:
    """A timer or hook installer: a receipt path and a remove that is logged."""

    def __init__(self, log: Log, name: str, receipt: Path) -> None:
        self.log, self.name, self.receipt = log, name, receipt

    def remove(self) -> dict[str, int]:
        self.log.steps.append(self.name)
        return {"removed": 1}


class UnitConfig:
    def __init__(self, state_directory: Path) -> None:
        self.state_directory = state_directory


class Units(Remover):
    def __init__(self, log: Log, name: str, state: Path) -> None:
        super().__init__(log, name, state / "receipt.json")
        self.config = UnitConfig(state)


class Secrets:
    def __init__(self, log: Log) -> None:
        self.log = log

    def clear(self, entry: str, field: str) -> bool:
        self.log.steps.append(f"clear {entry}:{field}")
        return True


class Runtime:
    def __init__(self, log: Log, tmp_path: Path) -> None:
        self.secrets = Secrets(log)
        self.units = Units(log, "model units", tmp_path / "model-units")

    def credentials(self) -> set[tuple[str, str]]:
        """As the real runtime: its models and the reranker, not the memory service's bearer,
        which the uninstall adds from the memory service's access (clean VM test of 0.3.0)."""
        return {("encoder/local", "token")}


class Databases:
    def __init__(self, log: Log, policy: object) -> None:
        self.log, self.policy = log, policy

    def plan(self) -> dict[str, object]:
        return {"mongodb": {"state": "managed"}, "neo4j": {"state": "foreign"}}

    def remove(self, name: str) -> dict[str, object]:
        self.log.steps.append(f"database {name}")
        return {"database": name, "removed": True}


class Packages:
    def __init__(self, log: Log, added: tuple[str, ...]) -> None:
        self.log, self.packages = log, added

    def added(self) -> tuple[str, ...]:
        return self.packages


class Runner:
    def __init__(self, log: Log, code: int = 0) -> None:
        self.log, self.code = log, code

    def __call__(self, argv, stdin, timeout, env) -> Ran:
        self.log.steps.append(" ".join(argv))
        return Ran(self.code, b"")


@pytest.fixture
def removal(installation, tmp_path):
    """The real installation, every effect replaced by a logged fake; three owned folders."""
    log = Log()
    roots = (tmp_path / "config", tmp_path / "data", tmp_path / "state")
    for root in roots:
        (root / "inner").mkdir(parents=True)
    installation.profile = installation.profile.model_copy(update={"owned_roots": roots})
    installation.timer = Remover(log, "finishing timer", tmp_path / "timer.json")
    installation.hooks = Remover(log, "claude hooks", tmp_path / "hooks.json")
    installation.application_units = Units(log, "application units", tmp_path / "app-units")
    installation.runtime = Runtime(log, tmp_path)
    installation.databases = Databases(log, installation.databases.policy)
    installation.packages = Packages(log, ("mongodb-org", "neo4j"))
    installation.runner = Runner(log)
    for state in (tmp_path / "app-units", tmp_path / "model-units"):
        state.mkdir()
    return NativeUninstaller(installation, tmp_path / "state-home" / "recovery.json"), log, roots


def test_the_plan_names_everything_and_changes_nothing(removal):
    uninstaller, log, roots = removal
    plan = uninstaller.plan()
    assert plan["mode"] == "dry-run"
    assert plan["databases"] == {"mongodb": "managed", "neo4j": "foreign"}
    assert plan["credentials"] == ["encoder/local:token", "memory/local:token"]
    assert plan["packages"] == ["mongodb-org", "neo4j"]
    assert set(map(str, roots)) <= set(plan["folders"])
    assert plan["memory_data_removed"] is True
    assert log.steps == []
    assert all(root.exists() for root in roots)


def test_apply_removes_in_reverse_install_order_then_the_folders(removal):
    uninstaller, log, roots = removal
    settings_files.save("installation.json", {"recall_deployment": "/x/recall.json"})
    report = uninstaller.apply()
    assert report["installation_record_removed"] is True
    assert settings_files.source("installation.json") is None
    privileged = " ".join(uninstaller.installer.databases.policy.privileged)
    assert log.steps == [
        "finishing timer",
        "claude hooks",
        "application units",
        "model units",
        "database neo4j",
        "database mongodb",
        "clear encoder/local:token",
        "clear memory/local:token",
        f"{privileged} env DEBIAN_FRONTEND=noninteractive apt-get purge --assume-yes -- "
        "mongodb-org neo4j",
        f"{privileged} apt-get update",
    ]
    assert report["credentials_cleared"] == 2
    assert report["home_folders_removed"] == []
    assert report["packages_purged"] == 2
    assert report["complete"] is True
    assert not any(root.exists() for root in roots)
    assert set(map(str, roots)) <= set(report["folders_removed"])


def test_no_added_packages_means_no_apt_command(removal):
    uninstaller, log, _roots = removal
    uninstaller.installer.packages = Packages(log, ())
    report = uninstaller.apply()
    assert report["packages_purged"] == 0
    assert report["installation_record_removed"] is False
    assert not any("apt-get" in step for step in log.steps)


def test_a_failed_purge_stops_before_the_folders(removal, tmp_path):
    uninstaller, log, roots = removal
    uninstaller.installer.runner = Runner(log, code=100)
    with pytest.raises(SetupError, match="package removal failed"):
        uninstaller.apply()
    assert all(root.exists() for root in roots)
    assert not (tmp_path / "state-home" / "recovery.json").exists()


def test_unit_installers_without_state_are_skipped(removal, tmp_path):
    uninstaller, log, _roots = removal
    (tmp_path / "app-units").rmdir()
    report = uninstaller.apply()
    assert report["application_units"] == {"removed": False, "units": 0}
    assert "application units" not in log.steps


def test_a_folder_that_is_a_symbolic_link_is_refused(removal, tmp_path):
    uninstaller, _log, roots = removal
    target = tmp_path / "elsewhere"
    target.mkdir()
    link = tmp_path / "linked"
    link.symlink_to(target)
    profile = uninstaller.profile.model_copy(update={"owned_roots": (*roots, link)})
    uninstaller.profile = profile
    with pytest.raises(SetupError, match="symbolic link"):
        uninstaller.apply()
    assert target.exists()


def test_a_named_file_is_removed_and_a_missing_one_is_skipped(removal, tmp_path):
    uninstaller, _log, roots = removal
    single = tmp_path / "single.json"
    single.write_text("{}")
    missing = tmp_path / "never-made"
    uninstaller.profile = uninstaller.profile.model_copy(
        update={"owned_roots": (*roots, single, missing)}
    )
    removed = uninstaller.apply()["folders_removed"]
    assert str(single) in removed
    assert str(missing) not in removed
    assert not single.exists()


@pytest.mark.parametrize("root", ["/", "HOME", "HOME_PARENT", "SETTINGS"])
def test_owned_roots_never_reach_root_home_or_the_claude_settings(installation, root):
    profile = installation.profile
    home = Path.home()
    chosen = {
        "/": Path("/"),
        "HOME": home,
        "HOME_PARENT": home.parent,
        "SETTINGS": profile.claude_settings.parent,
    }[root]
    data = profile.model_dump(mode="json")
    data["owned_roots"] = [str(chosen)]
    with pytest.raises(ValidationError, match="owned roots"):
        InstallProfile.model_validate_json(json.dumps(data))


def test_the_command_plans_by_default_and_refuses_a_relative_profile(installation):
    args = argparse.Namespace(profile=installation.profile_path, apply=False, dry_run=False)
    assert run_uninstall(args)["mode"] == "dry-run"
    relative = argparse.Namespace(profile=Path("installation.json"), apply=False, dry_run=False)
    with pytest.raises(SetupError, match="absolute --profile"):
        run_uninstall(relative)


def test_valid_owned_roots_are_accepted(installation, tmp_path):
    data = installation.profile.model_dump(mode="json")
    data["owned_roots"] = [str(tmp_path / "config"), str(tmp_path / "data")]
    profile = InstallProfile.model_validate_json(json.dumps(data))
    assert profile.owned_roots == (tmp_path / "config", tmp_path / "data")


def test_the_cli_runs_the_uninstall_plan(installation, capsys):
    assert main(["uninstall", "--profile", str(installation.profile_path)]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "dry-run"


@pytest.mark.parametrize("field", ["state_root", "database_state", "model_root"])
def test_an_installer_folder_that_is_home_is_refused_before_any_removal(removal, field):
    uninstaller, log, roots = removal
    profile = uninstaller.profile
    if field == "model_root":
        runtime = profile.runtime.model_copy(update={"model_root": Path.home()})
        profile = profile.model_copy(update={"runtime": runtime})
    else:
        profile = profile.model_copy(update={field: Path.home()})
    uninstaller.profile = profile
    with pytest.raises(SetupError, match="not a folder uninstall may delete"):
        uninstaller.apply()
    assert log.steps == []
    assert all(root.exists() for root in roots)


def test_a_folder_reaching_home_through_dots_is_refused(removal):
    uninstaller, log, roots = removal
    sneaky = Path.home() / "anamnema-never" / ".."
    uninstaller.profile = uninstaller.profile.model_copy(update={"owned_roots": (*roots, sneaky)})
    with pytest.raises(SetupError, match="not a folder uninstall may delete"):
        uninstaller.apply()
    assert log.steps == []


def test_a_folder_under_a_symbolic_link_is_refused(removal, tmp_path):
    uninstaller, log, roots = removal
    target = tmp_path / "elsewhere"
    (target / "inner").mkdir(parents=True)
    link = tmp_path / "linked"
    link.symlink_to(target)
    uninstaller.profile = uninstaller.profile.model_copy(
        update={"owned_roots": (*roots, link / "inner")}
    )
    with pytest.raises(SetupError, match="under a symbolic link"):
        uninstaller.apply()
    assert (target / "inner").exists()
    assert log.steps == []


def test_a_link_that_resolves_to_home_is_refused(removal, tmp_path):
    uninstaller, log, roots = removal
    alias = tmp_path / "home-alias"
    alias.symlink_to(Path.home())
    uninstaller.profile = uninstaller.profile.model_copy(update={"owned_roots": (*roots, alias)})
    with pytest.raises(SetupError, match="not a folder uninstall may delete"):
        uninstaller.apply()
    assert log.steps == []


def test_the_folder_holding_the_profile_is_deleted_last(removal):
    uninstaller, _log, roots = removal
    config = roots[0]
    uninstaller.installer.profile_path = config / "installation.json"
    removed = uninstaller.apply()["folders_removed"]
    assert removed[-1] == str(config)
    assert str(roots[1]) in removed


def test_the_recovery_file_is_written_before_the_folders_and_removed_after(removal, tmp_path):
    uninstaller, _log, _roots = removal
    seen = []
    real = uninstallation_module.delete

    def watching(path):
        seen.append(uninstaller.manifest.exists())
        return real(path)

    uninstallation_module.delete = watching
    try:
        uninstaller.apply()
    finally:
        uninstallation_module.delete = real
    assert seen and all(seen)
    assert not uninstaller.manifest.exists()


def test_a_recovery_file_inside_a_deleted_folder_is_refused(removal):
    uninstaller, log, roots = removal
    uninstaller.manifest = roots[2] / "recovery.json"
    with pytest.raises(SetupError, match="recovery file"):
        uninstaller.apply()
    assert log.steps == []


def resumable(tmp_path, monkeypatch, profile):
    state_home = tmp_path / "xdg-state"
    monkeypatch.setenv("XDG_STATE_HOME", str(state_home))
    left = tmp_path / "left-config"
    (left / "inner").mkdir(parents=True)
    manifest = Manifest(
        version=1,
        profile=profile,
        claude_settings=tmp_path / "settings.json",
        folders=(left, tmp_path / "already-gone"),
    )
    (state_home / "anamnema-uninstall").mkdir(mode=0o700, parents=True)
    path = state_home / "anamnema-uninstall" / "recovery.json"
    path.write_text(manifest.model_dump_json())
    path.chmod(0o600)
    return path, left


def test_a_stopped_uninstall_finishes_from_its_recovery_file(tmp_path, monkeypatch):
    profile = tmp_path / "left-config" / "installation.json"
    path, left = resumable(tmp_path, monkeypatch, profile)
    plan = run_uninstall(argparse.Namespace(profile=profile, apply=False, dry_run=False))
    gone = tmp_path / "already-gone"
    assert plan == {"mode": "dry-run", "resumes": str(path), "folders": [str(left), str(gone)]}
    done = run_uninstall(argparse.Namespace(profile=profile, apply=True, dry_run=False))
    assert done["folders_removed"] == [str(left)]
    assert not left.exists()
    assert not path.exists()


def test_a_recovery_file_for_another_profile_is_not_used(tmp_path, monkeypatch):
    path, left = resumable(tmp_path, monkeypatch, tmp_path / "other.json")
    missing = tmp_path / "left-config" / "installation.json"
    with pytest.raises(SetupError, match="cannot be read"):
        run_uninstall(argparse.Namespace(profile=missing, apply=True, dry_run=False))
    assert left.exists()
    assert path.exists()


def test_an_invalid_recovery_file_is_refused(tmp_path, monkeypatch):
    path, left = resumable(tmp_path, monkeypatch, tmp_path / "x.json")
    path.write_text("{}")
    with pytest.raises(SetupError, match="recovery file is invalid"):
        run_uninstall(argparse.Namespace(profile=tmp_path / "x.json", apply=True, dry_run=False))
    assert left.exists()


def test_a_missing_profile_without_a_recovery_file_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "empty-state"))
    with pytest.raises(SetupError, match="cannot be read"):
        run_uninstall(argparse.Namespace(profile=tmp_path / "gone.json", apply=True, dry_run=False))


def test_a_recovery_folder_it_cannot_use_stops_before_anything_is_removed(removal, tmp_path):
    uninstaller, log, roots = removal
    unusable = tmp_path / "loose-state" / "anamnema-uninstall"
    unusable.mkdir(parents=True, mode=0o755)
    unusable.chmod(0o755)
    uninstaller.manifest = unusable / "recovery.json"
    with pytest.raises(SetupError, match="private"):
        uninstaller.apply()
    assert log.steps == []
    assert all(root.exists() for root in roots)


def test_recovery_runs_even_when_the_profile_survives_but_its_config_is_gone(
    installation, tmp_path, monkeypatch
):
    profile = installation.profile_path
    path, left = resumable(tmp_path, monkeypatch, profile)
    installation.profile.memory_file.unlink()
    done = run_uninstall(argparse.Namespace(profile=profile, apply=True, dry_run=False))
    assert done["resumed"] is True
    assert not left.exists()
    assert not path.exists()
