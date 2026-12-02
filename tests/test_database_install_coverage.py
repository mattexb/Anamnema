"""Database install: a policy file, oversized output, unconfirmed logins and damaged receipts."""

from pathlib import Path

import pytest
from test_database_install import MARKER, Host, Vault, setup

from anamnema.database_install import DatabaseInstaller, Ran, database_policy
from anamnema.setup_config import SetupError

setup = setup


def test_a_database_policy_that_is_missing_or_wrong_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid database policy \(FileNotFoundError\)"):
        database_policy(tmp_path / "absent.json")
    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid database policy \(ValidationError\)"):
        database_policy(wrong)


def test_a_command_with_more_output_than_the_bound_stops_the_install(
    setup: tuple[DatabaseInstaller, Host, Vault],
) -> None:
    installer, _host, _vault = setup
    tight = installer.policy.model_copy(update={"max_output_bytes": 10})
    small = DatabaseInstaller(
        tight,
        installer.targets,
        installer.runner,
        installer.probe,
        installer.secrets,
        installer.state,
    )
    with pytest.raises(SetupError, match="output exceeds configured bound"):
        small.apply("mongodb")


@pytest.mark.parametrize(
    "stored",
    ["mongodb://[not-an-address/anamnema", "not a uri", "http://localhost/anamnema"],
)
def test_a_stored_uri_that_cannot_be_parsed_is_refused(
    setup: tuple[DatabaseInstaller, Host, Vault], stored: str
) -> None:
    installer, _host, vault = setup
    vault.values[("archive/mongodb", "uri")] = stored
    with pytest.raises(SetupError, match="stored archive URI cannot be parsed"):
        installer.apply("mongodb")


class Silent(Host):
    """A host whose database shells succeed but never print the confirmation marker."""

    def __init__(self, silent: str) -> None:
        super().__init__()
        self.silent = silent

    def __call__(
        self, argv: list[str], stdin: bytes | None, timeout: float, env: dict[str, str] | None
    ) -> Ran:
        result = super().__call__(argv, stdin, timeout, env)
        if self.silent in argv and MARKER.encode() in result.stdout:
            return Ran(0, b"")
        return result


def _installer(original: DatabaseInstaller, host: Host, vault: Vault) -> DatabaseInstaller:
    return DatabaseInstaller(original.policy, original.targets, host, host, vault, original.state)


def test_a_mongodb_bootstrap_that_does_not_confirm_keeps_its_receipt(
    setup: tuple[DatabaseInstaller, Host, Vault],
) -> None:
    installer, _host, vault = setup
    host = Silent("mongosh")
    unconfirmed_installer = _installer(installer, host, vault)
    with pytest.raises(SetupError, match="bootstrap did not confirm"):
        unconfirmed_installer.apply("mongodb")


def test_a_mongodb_login_that_does_not_confirm_is_refused_on_replay(
    setup: tuple[DatabaseInstaller, Host, Vault],
) -> None:
    installer, host, vault = setup
    installer.apply("mongodb")
    silent = Silent("mongosh")
    silent_login_installer = _installer(installer, silent, vault)
    with pytest.raises(SetupError, match="application login failed"):
        silent_login_installer.apply("mongodb")
    assert host.calls


def test_a_generated_neo4j_password_with_a_quote_cannot_be_carried_into_the_change(
    setup: tuple[DatabaseInstaller, Host, Vault],
) -> None:
    installer, _host, vault = setup
    vault.values[("graph/neo4j", "user")] = "neo4j"
    vault.values[("graph/neo4j", "password")] = "has'quote"
    with pytest.raises(SetupError, match="characters the change cannot carry"):
        installer.apply("neo4j")


def test_a_neo4j_login_that_fails_after_the_install_is_refused_on_replay(
    setup: tuple[DatabaseInstaller, Host, Vault],
) -> None:
    installer, host, _vault = setup
    installer.apply("neo4j")
    host.fail = {"cypher-shell"}
    with pytest.raises(SetupError, match="Neo4j login failed with the stored credential"):
        installer.apply("neo4j")


def test_a_damaged_or_misnamed_receipt_is_never_trusted(
    setup: tuple[DatabaseInstaller, Host, Vault],
) -> None:
    installer, host, vault = setup
    installer.files.directory(installer.state)
    installer.files.save(installer.state / "mongodb.json", b"{broken")
    with pytest.raises(SetupError, match="mongodb install receipt is invalid"):
        installer.apply("mongodb")
    other_host, other_vault = Host(), Vault()
    graph = _installer(installer, other_host, other_vault)
    graph.apply("neo4j")
    neo4j_receipt = (graph.state / "neo4j.json").read_bytes()
    installer.files.save(installer.state / "mongodb.json", neo4j_receipt)
    with pytest.raises(SetupError, match="mongodb install receipt names another database"):
        installer.apply("mongodb")
    assert host.calls == []
    assert not vault.values
