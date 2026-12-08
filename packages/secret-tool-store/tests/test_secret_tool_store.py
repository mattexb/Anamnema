"""secret-tool-store against a stand-in secret-tool that keeps items in memory."""

import subprocess

import pytest
from secret_tool_store import NOT_FOUND, Bus, Limits, SecretError, SecretStore


class FakeTool:
    """Answers like secret-tool: exit 1 silently for a missing item; ``fail`` breaks a verb."""

    def __init__(self) -> None:
        self.items: dict[tuple[str, ...], str] = {}
        self.calls: list[tuple[list[str], dict[str, object]]] = []
        self.fail: dict[str, tuple[int, str]] = {}
        self.change_on_store = False

    def __call__(self, argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        self.calls.append((argv, options))
        verb, rest = argv[1], argv[2:]
        if verb in self.fail:
            code, stderr = self.fail[verb]
            return subprocess.CompletedProcess(argv, code, "", stderr)
        if verb == "store":
            key = tuple(rest[2:])
            self.items[key] = "changed" if self.change_on_store else str(options["input"])
            return subprocess.CompletedProcess(argv, 0, "", "")
        key = tuple(rest)
        if verb == "lookup":
            if key in self.items:
                return subprocess.CompletedProcess(argv, 0, self.items[key], "")
            return subprocess.CompletedProcess(argv, NOT_FOUND, "", "")
        self.items.pop(key, None)
        return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.fixture
def tool() -> FakeTool:
    return FakeTool()


@pytest.fixture
def store(tool: FakeTool) -> SecretStore:
    return SecretStore("demo", runner=tool, limits=Limits(max_value_bytes=16))


def test_a_value_is_stored_on_a_pipe_read_back_and_cleared(
    store: SecretStore, tool: FakeTool
) -> None:
    store.store("db", "password", "s3cret")
    argv, options = tool.calls[0]
    assert "s3cret" not in argv
    assert options["input"] == "s3cret"
    assert argv[:4] == ["secret-tool", "store", "--label", "secret-tool-store demo db password"]
    assert store.lookup("db", "password") == "s3cret"
    assert store.clear("db", "password") is True
    assert store.clear("db", "password") is False


def test_the_session_bus_is_supplied_when_missing(
    store: SecretStore, tool: FakeTool, monkeypatch
) -> None:
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    store.clear("db", "password")
    environment = tool.calls[0][1]["env"]
    assert isinstance(environment, dict)
    assert environment["DBUS_SESSION_BUS_ADDRESS"].startswith("unix:path=/run/user/")
    assert tool.calls[0][1]["timeout"] == Bus().timeout_seconds


@pytest.mark.parametrize("bad", ["", " ", "two\nlines", "x" * 600])
def test_an_attribute_that_is_not_one_bounded_line_is_refused(store: SecretStore, bad: str) -> None:
    with pytest.raises(SecretError, match="bounded nonempty single lines"):
        store.attributes(bad, "field")


@pytest.mark.parametrize("value", ["", "a\x00b", "x" * 17])
def test_an_empty_nul_or_oversize_value_is_never_stored(store: SecretStore, value: str) -> None:
    with pytest.raises(SecretError, match="db:password: the value is empty, holds NUL"):
        store.store("db", "password", value)


def test_a_failed_or_unverified_store_is_an_error(store: SecretStore, tool: FakeTool) -> None:
    tool.fail["store"] = (1, "")
    with pytest.raises(SecretError, match="store failed"):
        store.store("db", "password", "s3cret")
    del tool.fail["store"]
    tool.change_on_store = True
    with pytest.raises(SecretError, match="read-back differs"):
        store.store("db", "password", "s3cret")
    tool.change_on_store = False
    tool.fail["lookup"] = (1, "")
    with pytest.raises(SecretError, match="store not verified"):
        store.store("db", "password", "s3cret")


def test_a_missing_or_oversize_value_is_not_returned(store: SecretStore, tool: FakeTool) -> None:
    with pytest.raises(SecretError, match="db:password is unavailable"):
        store.lookup("db", "password")
    tool.items[("service", "demo", "entry", "db", "field", "password")] = "x" * 17
    with pytest.raises(SecretError, match="byte limit"):
        store.lookup("db", "password")


def test_a_locked_keyring_is_never_read_as_absent(store: SecretStore, tool: FakeTool) -> None:
    tool.fail["lookup"] = (1, "Cannot autolaunch D-Bus")
    with pytest.raises(SecretError, match="check the keyring is unlocked"):
        store.clear("db", "password")


def test_a_clear_that_fails_or_leaves_the_item_is_an_error(
    store: SecretStore, tool: FakeTool
) -> None:
    tool.items[("service", "demo", "entry", "db", "field", "password")] = "s3cret"
    tool.fail["clear"] = (1, "")
    with pytest.raises(SecretError, match="clear failed"):
        store.clear("db", "password")
    tool.fail["clear"] = (0, "")
    with pytest.raises(SecretError, match="db:password is still present"):
        store.clear("db", "password")


def test_a_command_that_cannot_run_is_an_error() -> None:
    def broken(argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(argv, 1)

    with pytest.raises(SecretError, match="command failed"):
        SecretStore("demo", runner=broken).lookup("db", "password")


def test_text_that_is_not_utf8_is_refused(store: SecretStore) -> None:
    with pytest.raises(SecretError, match="UTF-8"):
        store.store("db", "password", "\ud800")
