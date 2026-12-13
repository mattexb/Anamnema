"""Installation: refused deployments, and each stage run for real against its own seams."""

import json
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from test_installation import installation as installation
from test_runtime_install import installer as installer

from anamnema import settings_files
from anamnema.database_install import Ran
from anamnema.finishing import FinishingBriefings, FinishingConfig
from anamnema.installation import NativeInstaller
from anamnema.judge_config import JudgeConfig
from anamnema.setup_config import SetupError


def edit(path: Path, **fields: object) -> None:
    data = json.loads(path.read_bytes())
    data.update(fields)
    path.write_text(json.dumps(data))


def rebuild(installation):
    return NativeInstaller(installation.profile, installation.profile_path)


def test_a_profile_path_that_is_not_absolute_is_refused(installation):
    relative_profile = Path("profile.json")
    with pytest.raises(SetupError, match="profile path must be absolute"):
        NativeInstaller(installation.profile, relative_profile)


def test_only_linux_is_supported(installation, monkeypatch):
    monkeypatch.setattr("anamnema.installation.platform.system", lambda: "Darwin")
    with pytest.raises(SetupError, match="Debian 13 Linux only"):
        rebuild(installation)


def test_an_unreadable_refresh_deployment_is_refused(installation):
    installation.profile.refresh_deployment_file.write_text("{not json")
    with pytest.raises(SetupError, match="refresh deployment cannot be read"):
        rebuild(installation)


@pytest.mark.parametrize(
    "file,field,value,message",
    [
        ("refresh_deployment_file", "instance", "someone-else", "owners differ"),
        ("capture_deployment_file", "config", "/elsewhere/setup.json", "installed setup profile"),
        (
            "capture_deployment_file",
            "archive_config",
            "/elsewhere/archive.json",
            "archive, graph and service profiles",
        ),
        ("capture_deployment_file", "cwd", "/elsewhere", "working directories differ"),
        (
            "capture_deployment_file",
            "service_config",
            "/elsewhere/service.json",
            "installed execution and memory service",
        ),
        (
            "refresh_deployment_file",
            "continuity_config",
            "/elsewhere/continuity.json",
            "different continuity deployment",
        ),
    ],
)
def test_a_deployment_that_disagrees_with_the_installed_profile_is_refused(
    installation, file, field, value, message
):
    edit(getattr(installation.profile, file), **{field: value})
    with pytest.raises(SetupError, match=message):
        rebuild(installation)


def test_the_memory_service_cannot_share_a_port_with_a_runtime_service(installation):
    service = json.loads(installation.profile.memory_service_file.read_bytes())
    service["bind"]["port"] = installation.setup.services.archive.port
    installation.profile.memory_service_file.write_text(json.dumps(service))
    with pytest.raises(SetupError, match="ports must be distinct"):
        rebuild(installation)


def with_briefings(installation, tmp_path: Path, judge: Path, service: Path | None = None) -> None:
    path = installation.profile.finish_file
    current = FinishingConfig.model_validate_json(path.read_bytes())
    briefings = FinishingBriefings(
        briefing_root=tmp_path / "briefings",
        stack_root=tmp_path / "stacks",
        judge_config=judge,
        service_config=service or installation.profile.memory_service_file,
        max_rebuilds=1,
    )
    path.write_text(current.model_copy(update={"briefings": briefings}).model_dump_json())


def test_a_finishing_judge_that_cannot_be_read_is_refused(installation, tmp_path):
    with_briefings(installation, tmp_path, tmp_path / "absent-judge.json")
    with pytest.raises(SetupError, match="finishing-chain judge configuration is invalid"):
        rebuild(installation)


@pytest.fixture
def judged(installation, tmp_path):
    judge = tmp_path / "judge.json"
    judge.write_text(
        JudgeConfig(
            executable=Path(sys.executable), cwd=tmp_path, model="fixture"
        ).model_dump_json()
    )
    with_briefings(installation, tmp_path, judge)
    return rebuild(installation), judge


def test_a_briefing_stage_composing_on_another_service_is_refused(installation, tmp_path):
    judge = tmp_path / "judge.json"
    judge.write_text(
        JudgeConfig(
            executable=Path(sys.executable), cwd=tmp_path, model="fixture"
        ).model_dump_json()
    )
    with_briefings(installation, tmp_path, judge, tmp_path / "another-service.json")
    with pytest.raises(SetupError, match="compose on the installed memory service"):
        rebuild(installation)


class Health:
    """A real loopback server that answers the memory service's health route."""

    def __init__(self) -> None:
        self.status, self.body, self.requests = 200, b"{}", []
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                owner.requests.append((self.path, self.headers.get("Authorization")))
                if owner.body is None:
                    self.wfile.write(b"this is not an http response\r\n\r\n")
                    return
                self.send_response(owner.status)
                self.send_header("Content-Length", str(len(owner.body)))
                self.end_headers()
                self.wfile.write(owner.body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    @property
    def port(self) -> int:
        return self.server.server_port


class Recorder:
    """Records each command the installer would run and answers with a chosen exit code."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.codes: dict[str, int] = {}

    def __call__(self, argv, stdin, timeout, env):
        self.commands.append(list(argv))
        return Ran(max((self.codes.get(word, 0) for word in argv), default=0), b"")


class Secrets:
    def __init__(self, credential: str) -> None:
        self.credential = credential
        self.asked: list[tuple[str, str]] = []

    def lookup(self, entry: str, field: str) -> str:
        self.asked.append((entry, field))
        return self.credential


class Runtime:
    """The model runtime stage, answering without downloading or starting anything."""

    def __init__(self, credential: str) -> None:
        self.secrets = Secrets(credential)
        self.applied: list[bool] = []
        self.verified = 0

    def apply(self, *, allow_downloads: bool) -> dict[str, int]:
        self.applied.append(allow_downloads)
        return {"downloaded": 0}

    def verify(self) -> dict[str, bool]:
        self.verified += 1
        return {"verified": True}


class Databases:
    def __init__(self, policy) -> None:
        self.policy = policy
        self.applied: list[str] = []

    def apply(self, name: str) -> None:
        self.applied.append(name)


class Packages:
    """apt's history, as the installer reads it."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def intend(self, request: str) -> list[str]:
        self.calls.append(f"intend {request}")
        return ["-o", "Anamnema::Operation=anamnema-fixture"]

    def added(self) -> tuple[str, ...]:
        self.calls.append("added")
        return ("synthetic-added",)


class Units:
    def __init__(self) -> None:
        self.applied: list[tuple[str, ...]] = []

    def apply(self, units) -> None:
        self.applied.append(tuple(sorted(units)))


class Graph:
    def __init__(self, fail: bool = False) -> None:
        self.fail, self.closed, self.schema = fail, False, 0

    def ensure_schema(self) -> None:
        self.schema += 1
        if self.fail:
            raise SetupError("graph refused its schema")

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def system(installation, monkeypatch, tmp_path):
    """The installation with Debian 13 reported, and every outside effect recorded."""
    monkeypatch.setattr(
        "anamnema.installation.platform.freedesktop_os_release",
        lambda: {"ID": "debian", "VERSION_ID": "13"},
    )
    systemctl = installation.profile.runtime.manager.systemctl
    systemctl.write_text("#!/bin/sh\nexit 0\n")
    systemctl.chmod(0o700)
    installation.runner = Recorder()
    installation.runtime = Runtime("synthetic-" + "bearer")
    installation.databases = Databases(installation.databases.policy)
    installation.packages = Packages()
    installation.application_units = Units()
    graph = Graph()
    monkeypatch.setattr("anamnema.installation.connect_graph", lambda *_: graph)
    installation.graph = graph
    with Health() as server:
        serve_on(installation, server)
        installation.health = server
        yield installation


def serve_on(installation, server) -> None:
    bind = installation.service.bind.model_copy(update={"host": "127.0.0.1", "port": server.port})
    installation.service = installation.service.model_copy(update={"bind": bind})


def test_unknown_checkpoint_is_refused_before_any_effect(system):
    with pytest.raises(SetupError, match="unknown installation checkpoint"):
        system.apply(allow_downloads=False, through="nowhere")
    assert system.runner.commands == []
    assert system.databases.applied == []


def test_the_platform_stage_accepts_a_debian_13_login(system):
    report = system.apply(allow_downloads=False, through="platform")
    assert report["completed"] == ["platform"]
    assert report["complete"] is False


@pytest.mark.parametrize(
    "release", [{"ID": "ubuntu", "VERSION_ID": "13"}, {"ID": "debian", "VERSION_ID": "12"}, {}]
)
def test_any_other_distribution_or_release_is_refused(system, monkeypatch, release):
    monkeypatch.setattr("anamnema.installation.platform.freedesktop_os_release", lambda: release)
    with pytest.raises(SetupError, match="non-root Debian 13 login"):
        system.apply(allow_downloads=False, through="platform")


@pytest.mark.parametrize(
    "choices",
    [{"run_when_logged_out": True}, {"service_scope": "system"}],
)
def test_unattended_or_system_scope_workers_are_refused(system, choices):
    updated = system.setup.choices.model_copy(update=choices)
    system.setup = system.setup.model_copy(update={"choices": updated})
    with pytest.raises(SetupError, match="does not support unattended or system-scope"):
        system.apply(allow_downloads=False, through="platform")


@pytest.mark.parametrize("field", ["application", "models"])
def test_an_account_other_than_the_logged_in_user_is_refused(system, field):
    accounts = system.setup.choices.accounts.model_copy(update={field: "someone_else"})
    choices = system.setup.choices.model_copy(update={"accounts": accounts})
    system.setup = system.setup.model_copy(update={"choices": choices})
    with pytest.raises(SetupError, match="must be the logged-in user"):
        system.apply(allow_downloads=False, through="platform")


def test_prerequisites_update_then_install_the_listed_packages(system):
    system.apply(allow_downloads=False, through="prerequisites")
    update, install = system.runner.commands
    privileged = list(system.databases.policy.privileged)
    assert update == [*privileged, "apt-get", "update"]
    assert install[: len(privileged)] == privileged
    assert "apt-get" in install
    assert install[-len(system.profile.prerequisite_packages) :] == list(
        system.profile.prerequisite_packages
    )
    marker = install.index("Anamnema::Operation=anamnema-fixture")
    assert install[marker - 1] == "-o"
    assert marker < install.index("--")


def test_a_refused_apt_command_stops_the_installation(system):
    system.runner.codes["apt-get"] = 100
    with pytest.raises(SetupError, match="prerequisite preparation failed"):
        system.apply(allow_downloads=False, through="prerequisites")
    assert len(system.runner.commands) == 1
    assert system.databases.applied == []


def test_both_databases_are_applied_then_models_and_the_schema(system):
    report = system.apply(allow_downloads=True, through="schema")
    assert system.databases.applied == ["mongodb", "neo4j"]
    assert system.packages.calls == ["intend prerequisites", "added"]
    assert system.runtime.applied == [True]
    assert system.graph.schema == 1
    assert system.graph.closed
    assert report["completed"][-3:] == ["databases", "models", "schema"]


def test_the_graph_is_released_when_its_schema_is_refused(system):
    system.graph.fail = True
    with pytest.raises(SetupError, match="graph refused its schema"):
        system.apply(allow_downloads=False, through="schema")
    assert system.graph.closed


def test_services_wait_for_an_authenticated_health_answer(system):
    report = system.apply(allow_downloads=False, through="services")
    assert report["completed"][-1] == "services"
    assert system.health.requests == [(system.service.health_path, "Bearer synthetic-bearer")]
    assert system.runtime.secrets.asked == [("memory/local", "token")]
    assert system.application_units.applied == [
        ("anamnema-capture.service", "anamnema-memory.service")
    ]


@pytest.mark.parametrize(
    "status,body,message",
    [
        (500, b"{}", "did not pass authenticated health"),
        (200, b"x" * 1_000_000, "health response exceeded its bound"),
        (200, None, "not ready; owned units retained"),
    ],
)
def test_a_health_answer_that_is_wrong_stops_the_installation(system, status, body, message):
    system.health.status, system.health.body = status, body
    system.service = system.service.model_copy(update={"max_response_bytes": 100})
    with pytest.raises(SetupError, match=message):
        system.apply(allow_downloads=False, through="services")


def test_a_service_that_stays_unready_exhausts_the_retry_budget(system):
    system.health.status = 503
    with pytest.raises(SetupError, match="readiness retry budget exhausted"):
        system.apply(allow_downloads=False, through="services")
    assert len(system.health.requests) > 1


def test_a_service_that_is_not_listening_exhausts_the_retry_budget(system):
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        closed = reserved.getsockname()[1]
    bind = system.service.bind.model_copy(update={"host": "127.0.0.1", "port": closed})
    system.service = system.service.model_copy(update={"bind": bind})
    with pytest.raises(SetupError, match="transport not ready"):
        system.apply(allow_downloads=False, through="services")


def test_health_needs_exactly_one_credential_selector_for_this_installation(system):
    system.service = system.service.model_copy(update={"access": ()})
    with pytest.raises(SetupError, match="explicit bearer selector"):
        system.apply(allow_downloads=False, through="services")


@pytest.mark.parametrize("token", ["", "has a space"])
def test_a_credential_that_cannot_be_a_bearer_token_is_refused(system, token):
    system.runtime = Runtime(token)
    with pytest.raises(SetupError, match="not a valid bearer token"):
        system.apply(allow_downloads=False, through="services")


def test_doctor_reads_health_units_and_hooks_without_changing_them(system):
    system.check_health()
    assert system.health.requests == [(system.service.health_path, "Bearer synthetic-bearer")]
    assert system.application_units_wanted() == [
        "anamnema-capture.service",
        "anamnema-memory.service",
    ]
    assert system.hooks_changed() is True
    system.apply(allow_downloads=False, through="hooks")
    assert system.hooks_changed() is False
    assert record_profile(system) == str(system.profile_path)


def record_profile(system) -> str:
    return json.loads(settings_files.text("installation.json"))["profile"]


def test_hooks_are_registered_in_the_claude_settings(system):
    report = system.apply(allow_downloads=False, through="hooks")
    assert report["completed"][-1] == "hooks"
    record = json.loads(settings_files.text("installation.json"))
    assert record["recall_deployment"] == str(system.profile.recall_deployment_file)
    settings = json.loads(system.profile.claude_settings.read_text(encoding="utf-8"))
    assert "UserPromptSubmit" in settings["hooks"]
    assert "--facts-dir" not in json.dumps(settings)


def test_a_judge_adds_the_web_chain_to_the_registered_hooks(
    installation, monkeypatch, tmp_path, system
):
    judge = tmp_path / "judge.json"
    judge.write_text(
        JudgeConfig(
            executable=Path(sys.executable), cwd=tmp_path, model="fixture"
        ).model_dump_json()
    )
    with_briefings(installation, tmp_path, judge)
    chained = rebuild(installation)
    chained.runner, chained.application_units = system.runner, system.application_units
    chained.runtime, chained.databases = system.runtime, system.databases
    chained.packages = system.packages
    chained.service = system.service
    chained.apply(allow_downloads=False, through="hooks")
    written = chained.profile.claude_settings.read_text(encoding="utf-8")
    assert "--facts-dir" in written
    assert str(judge) in written
    # web-store reaches the memory service, which judges repeats on its own model.
    assert f"--store-arg={chained.profile.memory_service_file}" in written
    assert "--store-arg=--service-config" in written
    assert "--store-arg=--merge-model-file" not in written
    serve = chained._units()["anamnema-memory.service"].command  # pyright: ignore[reportPrivateUsage]
    assert serve[serve.index("--merge-model-file") + 1] == str(
        chained.profile.runtime.notes_identity_file
    )


def test_the_schedule_installs_the_finishing_timer(system):
    report = system.apply(allow_downloads=False, through="schedule")
    assert report["completed"][-1] == "schedule"
    units = sorted(p.name for p in system.profile.runtime.manager.units_directory.iterdir())
    assert any(name.endswith(".timer") for name in units)


def test_a_full_installation_verifies_and_a_repeat_verifies_again(system):
    first = system.apply(allow_downloads=False)
    assert first["complete"] is True
    assert first["stopped_after"] == "verify"
    checks = system.runtime.verified
    second = system.apply(allow_downloads=False)
    assert second["complete"] is True
    assert system.runtime.verified == checks + 1
    assert system.runner.commands[-1][-3:] == ["is-active", "--quiet", system.timer.timer]


def test_an_inactive_timer_fails_the_final_verification(system):
    system.apply(allow_downloads=False, through="schedule")
    system.runner.codes["is-active"] = 3
    with pytest.raises(SetupError, match="finishing-chain timer is not active"):
        system.apply(allow_downloads=False)
