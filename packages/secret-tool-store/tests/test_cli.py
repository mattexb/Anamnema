"""The secret-tool-store command against the in-memory stand-in for secret-tool."""

import io
import json
import subprocess

import pytest
from secret_tool_store import SecretError, SecretStore
from secret_tool_store.cli import (
    ITEM_ENV,
    NAMESPACE_ENV,
    item,
    main,
    secret_environment,
)
from test_secret_tool_store import FakeTool


class Commands:
    """Records each command run and answers with ``returncode`` and ``stdout``."""

    def __init__(self, returncode: int = 0, stdout: str = "") -> None:
        self.returncode, self.stdout = returncode, stdout
        self.calls: list[tuple[list[str], dict[str, object]]] = []

    def __call__(self, argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, options))
        return subprocess.CompletedProcess(argv, self.returncode, self.stdout, None)


@pytest.fixture
def store() -> SecretStore:
    keyring = SecretStore("demo", runner=FakeTool())
    keyring.store("db", "password", "s3cret")
    return keyring


def test_an_item_splits_at_the_last_colon() -> None:
    assert item("host:8080:token") == ("host:8080", "token")
    for bad in ("db", ":field", "db:"):
        with pytest.raises(SecretError, match="ENTRY:FIELD"):
            item(bad)


def test_run_puts_secrets_in_the_command_environment_only(
    store: SecretStore, capsys: pytest.CaptureFixture[str]
) -> None:
    commands = Commands(returncode=3)
    argv = ["run", "--secret", "PW=db:password", "--", "tool", "--flag"]
    assert main(argv, store, command=commands) == 3
    called, options = commands.calls[0]
    assert called == ["tool", "--flag"]
    assert options["env"]["PW"] == "s3cret"  # type: ignore[index]
    assert "s3cret" not in capsys.readouterr().out


@pytest.mark.parametrize("spec", ["PW", "1PW=db:password", "PW=db"])
def test_a_malformed_secret_is_refused(store: SecretStore, spec: str) -> None:
    with pytest.raises(SecretError):
        secret_environment(store, [spec], {})


def test_run_needs_a_command(store: SecretStore, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["run", "--secret", "PW=db:password"], store) == 1
    assert "give the command" in capsys.readouterr().err


def test_store_takes_stdin_or_a_command_and_drops_one_newline(
    store: SecretStore, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["store", "api:token"], store, stdin=io.StringIO("from-stdin\n")) == 0
    assert store.lookup("api", "token") == "from-stdin"
    commands = Commands(stdout="printed\n\n")
    assert main(["store", "api:token", "--", "make-token"], store, command=commands) == 0
    assert store.lookup("api", "token") == "printed\n"
    out = capsys.readouterr().out.splitlines()
    assert [json.loads(line) for line in out] == [{"stored": "api:token"}] * 2


def test_a_command_that_fails_stores_nothing(
    store: SecretStore, capsys: pytest.CaptureFixture[str]
) -> None:
    commands = Commands(returncode=2, stdout="partial")
    assert main(["store", "api:token", "--", "make-token"], store, command=commands) == 1
    assert "exited 2; nothing was stored" in capsys.readouterr().err
    with pytest.raises(SecretError):
        store.lookup("api", "token")


def test_clear_says_whether_the_item_was_there(
    store: SecretStore, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["clear", "db:password"], store) == 0
    assert main(["clear", "db:password"], store) == 0
    answers = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [answer["was_present"] for answer in answers] == [True, False]


def test_askpass_prints_the_named_secret(
    store: SecretStore, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ITEM_ENV, "db:password")
    assert main(["askpass"], store) == 0
    assert capsys.readouterr().out == "s3cret\n"


def test_without_a_namespace_nothing_runs(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(NAMESPACE_ENV, raising=False)
    assert main(["clear", "db:password"]) == 1
    assert "name the namespace" in capsys.readouterr().err


def test_the_namespace_builds_the_store(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(NAMESPACE_ENV, "demo")
    monkeypatch.setenv("PATH", "")
    assert main(["clear", "db:password"]) == 1


def test_the_bare_askpass_program_needs_its_namespace(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(NAMESPACE_ENV, raising=False)
    monkeypatch.setattr("sys.argv", ["/usr/local/bin/secret-tool-store-askpass"])
    assert main() == 1
    assert "name the namespace" in capsys.readouterr().err
