"""Remove everything `anamnema install` put on the machine, memory data included.

The order is the installation's in reverse: the finishing chain's timer, the Claude hooks, the
application and model services, the databases, the stored credentials, the system packages the
installation added, then the operator's own folders. Each component removes only what its
receipt says it owns; a database, unit or file someone else made stays, and the plan names it.
Every step can run again, so an interrupted uninstall finishes on the next run.
"""

import os
import shutil
from pathlib import Path
from typing import Literal, cast

from pydantic import ValidationError

from anamnema import home_folders, settings_files
from anamnema.installation import NativeInstaller
from anamnema.private_files import PrivateFiles
from anamnema.setup_config import SetupError, StrictModel
from anamnema.user_services import UserServiceInstaller

APT_ENV = ("env", "DEBIAN_FRONTEND=noninteractive")
MANIFEST_BYTES = 65536


class Manifest(StrictModel):
    """What is left to delete once the folders start going, kept outside all of them."""

    version: Literal[1]
    profile: Path
    claude_settings: Path
    folders: tuple[Path, ...]


def manifest_path() -> Path:
    """The recovery file, in its own private folder under the user's state home (XDG)."""
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "anamnema-uninstall" / "recovery.json"


def deletable(path: Path, claude_settings: Path) -> None:
    """Every folder uninstall deletes passes this before anything is removed: no `..`, no
    symbolic-link ancestor, and neither the path nor what it resolves to is a filesystem root,
    home, a parent of home or a folder holding the Claude settings."""
    if not path.is_absolute() or ".." in path.parts:
        raise SetupError(f"{path} is not a folder uninstall may delete; nothing removed")
    if any(part.is_symlink() for part in path.parents):
        raise SetupError(f"{path} lies under a symbolic link; nothing removed")
    home, settings = Path.home().resolve(), claude_settings.resolve()
    for candidate in (path, path.resolve()):
        if (
            candidate == candidate.parent
            or candidate == home
            or candidate in home.parents
            or settings.is_relative_to(candidate)
        ):
            raise SetupError(f"{path} is not a folder uninstall may delete; nothing removed")


def delete(path: Path) -> bool:
    if path.is_symlink():
        raise SetupError(f"{path} is a symbolic link; not followed, not removed")
    if not path.exists():
        return False
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return True


def read_manifest(path: Path) -> Manifest | None:
    files = PrivateFiles(0o700, 0o600, ".anamnema-uninstall-")
    try:
        raw = files.read(path, MANIFEST_BYTES)
    except FileNotFoundError:
        return None
    try:
        return Manifest.model_validate_json(raw)
    except ValidationError as exc:
        raise SetupError("uninstall recovery file is invalid; nothing removed") from exc


def finish_folders(manifest: Manifest, path: Path) -> list[str]:
    """Delete what an interrupted uninstall left, checked again, then the recovery file."""
    for folder in manifest.folders:
        deletable(folder, manifest.claude_settings)
    removed = [str(folder) for folder in manifest.folders if delete(folder)]
    path.unlink()
    path.parent.rmdir()
    return removed


class NativeUninstaller:
    """Plan by default; `apply` removes. No backup is made: the memory goes with it."""

    def __init__(self, installer: NativeInstaller, manifest: Path | None = None) -> None:
        self.installer = installer
        self.profile = installer.profile
        self.manifest = manifest or manifest_path()

    def plan(self) -> dict[str, object]:
        """Read-only: what apply would remove, from the receipts and folders that exist now."""
        i = self.installer
        return {
            "mode": "dry-run",
            "finishing_timer": i.timer.receipt.exists(),
            "claude_hooks": i.hooks.receipt.exists(),
            "application_units": i.application_units.receipt.exists(),
            "model_units": i.runtime.units.receipt.exists(),
            "databases": {
                name: cast(dict[str, object], report)["state"]
                for name, report in i.databases.plan().items()
            },
            "credentials": [f"{e}:{f}" for e, f in sorted(self._credentials())],
            "packages": list(i.packages.added()),
            "folders": [str(path) for path in self._folders() if os.path.lexists(path)],
            "memory_data_removed": True,
        }

    def apply(self) -> dict[str, object]:
        i = self.installer
        folders = self._folders()
        for path in folders:
            deletable(path, self.profile.claude_settings)
            if self.manifest.is_relative_to(path):
                raise SetupError(
                    f"the uninstall recovery file {self.manifest} lies inside {path}; "
                    "set XDG_STATE_HOME elsewhere; nothing removed"
                )
        # The recovery folder is made and checked now, before anything is removed, so a state
        # home it cannot use stops the uninstall while everything is still in place.
        recovery = PrivateFiles(0o700, 0o600, ".anamnema-uninstall-")
        recovery.directory(self.manifest.parent)
        report: dict[str, object] = {"mode": "apply"}
        report["finishing_timer"] = i.timer.remove()
        report["claude_hooks"] = i.hooks.remove()
        record = settings_files.source("installation.json")
        if record is not None:
            record.unlink()
        report["installation_record_removed"] = record is not None
        report["application_units"] = self._units(i.application_units)
        report["model_units"] = self._units(i.runtime.units)
        report["home_folders_removed"] = home_folders.remove_created(self.profile.state_root)
        report["databases"] = [i.databases.remove("neo4j"), i.databases.remove("mongodb")]
        report["credentials_cleared"] = sum(
            i.runtime.secrets.clear(entry, field) for entry, field in sorted(self._credentials())
        )
        report["packages_purged"] = self._purge(i.packages.added())
        manifest = Manifest(
            version=1,
            profile=self.installer.profile_path,
            claude_settings=self.profile.claude_settings,
            folders=folders,
        )
        recovery.save(self.manifest, manifest.model_dump_json().encode("utf-8"))
        report["folders_removed"] = finish_folders(manifest, self.manifest)
        report["complete"] = True
        return report

    def _credentials(self) -> set[tuple[str, str]]:
        """The runtimes' items and this instance's memory service bearer: the clean VM test of
        0.3.0 left `memory/local:token` in the keyring, because only the runtimes were listed."""
        i = self.installer
        memory = {
            (item.entry, item.field)
            for item in i.service.access
            if item.instance == self.profile.instance
        }
        return i.runtime.credentials() | memory

    @staticmethod
    def _units(installer: UserServiceInstaller) -> dict[str, bool | int]:
        """A unit installer whose state folder is gone has nothing left to remove."""
        if not installer.config.state_directory.exists():
            return {"removed": False, "units": 0}
        return installer.remove()

    def _purge(self, packages: tuple[str, ...]) -> int:
        """Purge exactly the packages the installation added, then refresh the apt lists so
        the removed sources leave no index behind."""
        if not packages:
            return 0
        policy = self.installer.databases.policy
        prefix = list(policy.privileged)
        commands = (
            [*prefix, *APT_ENV, "apt-get", "purge", "--assume-yes", "--", *packages],
            [*prefix, "apt-get", "update"],
        )
        for command in commands:
            if self.installer.runner(command, None, policy.command_seconds, None).code:
                raise SetupError(
                    "package removal failed; check sudo authorization and APT state, then rerun"
                )
        return len(packages)

    def _folders(self) -> tuple[Path, ...]:
        """The installer's own state and models, then the operator's folders for this install.

        A folder holding the profile goes last: an uninstall stopped before the end still finds
        the profile and the configuration it names, so the same command finishes it.
        """
        p = self.profile
        named = tuple(
            dict.fromkeys((p.state_root, p.database_state, p.runtime.model_root, *p.owned_roots))
        )
        holds_profile = [path for path in named if self.installer.profile_path.is_relative_to(path)]
        return (*[path for path in named if path not in holds_profile], *holds_profile)
