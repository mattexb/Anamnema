"""``anamnema doctor``: one plain line per part, a fix for each failure, nothing changed."""

import json
import subprocess

import pytest

from anamnema import doctor, settings_files
from anamnema.cli import main
from anamnema.setup_config import SetupError


class Done:
    def __init__(self, code: int) -> None:
        self.returncode = code


class Manager:
    systemctl = "/usr/bin/systemctl"
    command_seconds = 5.0


class Runtime:
    manager = Manager()
    runtime = object()


class Profile:
    runtime = Runtime()


class Timer:
    timer = "anamnema-finish.timer"


class Databases:
    def __init__(self, complete: bool) -> None:
        self.complete = complete

    def plan(self):
        return {"mongodb": {"complete": True}, "neo4j": {"complete": self.complete}}


class RuntimeChecks:
    def __init__(self, error: Exception | None) -> None:
        self.error = error

    def verify(self):
        if self.error:
            raise self.error
        return {"notes_identity": "fixture"}


class Installer:
    def __init__(self, *, healthy: bool = True) -> None:
        self.profile = Profile()
        self.setup = object()
        self.timer = Timer()
        self.databases = Databases(healthy)
        self.runtime = RuntimeChecks(None if healthy else SetupError("encoder does not answer"))
        self.healthy = healthy

    def check_health(self):
        if not self.healthy:
            raise SetupError("memory service credential is not a valid bearer token")

    def application_units_wanted(self):
        return ["anamnema-memory"]

    def hooks_changed(self):
        return not self.healthy


@pytest.fixture
def installed_here(tmp_path, monkeypatch):
    profile = tmp_path / "profile.json"
    settings_files.save("installation.json", {"profile": str(profile)})
    calls = []

    def run(command, **_kw):
        calls.append(command)
        return Done(0)

    monkeypatch.setattr(doctor, "install_profile", lambda path: path)
    monkeypatch.setattr(doctor, "model_units", lambda runtime, setup: {"anamnema-encoder": 1})
    monkeypatch.setattr(doctor.process_start, "run", run)
    return profile, calls


def test_without_an_install_doctor_says_so_and_how_to_install(capsys):
    assert main(["doctor"]) == 2
    answer = json.loads(capsys.readouterr().out)
    assert answer["healthy"] is False
    installed = [line for line in answer["checks"] if line["name"] == "installed"][0]
    assert installed["status"] == "fail"
    assert installed["fix"].startswith("anamnema install")


def test_a_healthy_install_is_all_ok(installed_here, monkeypatch, capsys):
    profile, calls = installed_here
    monkeypatch.setattr(doctor, "NativeInstaller", lambda loaded, path: Installer())
    assert main(["doctor"]) == 0
    answer = json.loads(capsys.readouterr().out)
    assert answer["healthy"] is True
    assert {line["name"] for line in answer["checks"]} == {
        "settings",
        "installed",
        "models",
        "memory service",
        "databases",
        "background services",
        "hooks",
        "finishing chain",
    }
    assert [
        "/usr/bin/systemctl",
        "--user",
        "is-active",
        "--quiet",
        "anamnema-encoder",
        "anamnema-memory",
    ] in calls
    assert str(profile) in answer["checks"][1]["says"]


def test_each_failing_part_names_what_and_the_fix(installed_here, monkeypatch, capsys):
    profile, _calls = installed_here
    monkeypatch.setattr(doctor, "NativeInstaller", lambda loaded, path: Installer(healthy=False))
    monkeypatch.setattr(doctor.process_start, "run", lambda command, **_kw: Done(3))
    assert main(["doctor"]) == 2
    lines = {line["name"]: line for line in json.loads(capsys.readouterr().out)["checks"]}
    assert lines["models"]["says"] == "encoder does not answer"
    assert lines["databases"]["says"] == "not installed: neo4j"
    assert lines["background services"]["says"].startswith("not running:")
    assert lines["hooks"]["status"] == "fail"
    assert lines["finishing chain"]["fix"] == f"anamnema install --profile {profile} --apply"


def test_an_unreadable_install_and_a_silent_service_manager_are_failures(
    installed_here, monkeypatch
):
    def unreadable(loaded, path):
        raise SetupError("invalid recall deployment (ValidationError)")

    monkeypatch.setattr(doctor, "NativeInstaller", unreadable)
    lines = doctor.run_doctor(None)["checks"]
    assert lines[1]["status"] == "fail"
    assert "unreadable" in lines[1]["says"]

    def silent(command, **_kw):
        raise subprocess.TimeoutExpired(command, 5)

    monkeypatch.setattr(doctor.process_start, "run", silent)
    with pytest.raises(SetupError, match="did not answer"):
        doctor._active("/usr/bin/systemctl", ["x"], 1.0)


def test_changed_settings_are_counted_and_a_broken_one_fails(own_settings):
    settings_files.save("briefing.json", {"context_tokens": 1000000})
    settings_files.save("notes_prompt.txt", "my prompt {slice}\n")
    assert doctor._check("settings", "", doctor._settings).says.startswith("2 changed")
    (own_settings / "speech.json").write_text("{broken", encoding="utf-8")
    line = doctor._check("settings", "anamnema config reset <name>", doctor._settings)
    assert line.status == "fail"
    assert line.fix == "anamnema config reset <name>"
