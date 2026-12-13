"""``anamnema doctor``: whether every part of the installed memory is healthy, one line each.

Read-only: it repeats the installer's own live verification without changing anything (no unit
is enabled or restarted, no receipt written, no hook merged). Each line says what it found in
plain words and, when something is wrong, the one Anamnema command that fixes it, so a problem is
never fixed by editing Anamnema's code. The settings page shows the same lines.
"""

import argparse
import json
import subprocess
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from anamnema import installed, process_start, settings_files
from anamnema.config_cli import shipped
from anamnema.install_profile import install_profile
from anamnema.installation import NativeInstaller
from anamnema.runtime_install import model_units
from anamnema.setup_config import SetupError

OK, WARN, FAIL = "ok", "warn", "fail"
REINSTALL = "anamnema install --profile {profile} --apply"


@dataclass(frozen=True)
class Line:
    """One part of the system: its state in plain words and the command that fixes it."""

    name: str
    status: str
    says: str
    fix: str = ""


def add_doctor(parser: argparse.ArgumentParser) -> None:
    """``anamnema doctor``: no options; it reads the installation record."""
    del parser


def run_doctor(args: argparse.Namespace) -> dict[str, Any]:
    """``anamnema doctor``: the report."""
    del args
    return report()


def report() -> dict[str, Any]:
    """Every check's line, and whether all are healthy."""
    lines = _lines()
    return {
        "healthy": all(line.status == OK for line in lines),
        "checks": [asdict(x) for x in lines],
    }


def _lines() -> list[Line]:
    settings = _check("settings", "anamnema config reset <name>", _settings)
    profile = installed.installation().profile
    if profile is None:
        return [
            settings,
            Line(
                "installed",
                FAIL,
                "Anamnema is not installed here",
                REINSTALL.format(profile="FILE"),
            ),
        ]
    fix = REINSTALL.format(profile=profile)
    try:
        installer = NativeInstaller(install_profile(profile), profile)
    except SetupError as exc:
        return [
            settings,
            Line("installed", FAIL, f"the installation files are unreadable: {exc}", fix),
        ]
    return [
        settings,
        Line("installed", OK, f"installed from {profile}"),
        _check("models", fix, installer.runtime.verify, "the models answer"),
        _check("memory service", fix, installer.check_health, "the memory service answers"),
        _check("databases", fix, lambda: _databases(installer), "both databases are installed"),
        _check("background services", fix, lambda: _units(installer), "every service is running"),
        _check("hooks", fix, lambda: _hooks(installer), "the assistant's hooks are as installed"),
        _check("finishing chain", fix, lambda: _timer(installer), "the finishing timer is active"),
    ]


def _check(name: str, fix: str, probe: Callable[[], object], ok: str = "") -> Line:
    try:
        said = probe()
    except (SetupError, OSError, ValueError) as exc:
        return Line(name, FAIL, str(exc), fix)
    return Line(name, OK, said if isinstance(said, str) else ok)


def _settings() -> str:
    changed = [name for name in shipped() if settings_files.source(name) is not None]
    for name in changed:
        text = settings_files.text(name)
        if name.endswith(".json"):
            json.loads(text)
    return f"{len(changed)} changed by you, the rest as shipped" if changed else "all as shipped"


def _databases(installer: NativeInstaller) -> None:
    states = cast(dict[str, dict[str, object]], installer.databases.plan())
    missing = [name for name, state in states.items() if not state["complete"]]
    if missing:
        raise SetupError(f"not installed: {', '.join(missing)}")


def _active(systemctl: Path, names: list[str], seconds: float) -> None:
    try:
        done = process_start.run(
            [str(systemctl), "--user", "is-active", "--quiet", *names],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=seconds,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SetupError("the service manager did not answer") from exc
    if done.returncode:
        raise SetupError(f"not running: {', '.join(names)}")


def _units(installer: NativeInstaller) -> None:
    manager = installer.profile.runtime.manager
    names = sorted(
        [
            *installer.application_units_wanted(),
            *model_units(installer.profile.runtime.runtime, installer.setup),
        ]
    )
    _active(manager.systemctl, names, manager.command_seconds)


def _hooks(installer: NativeInstaller) -> None:
    if installer.hooks_changed():
        raise SetupError("the assistant's hooks differ from what was installed")


def _timer(installer: NativeInstaller) -> None:
    manager = installer.profile.runtime.manager
    _active(manager.systemctl, [installer.timer.timer], manager.command_seconds)
