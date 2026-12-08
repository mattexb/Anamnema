"""Fresh installs only, configuration before the first start, secrets never in argv, and a
replay that resumes after the last finished step without re-initializing anything."""

import json
from pathlib import Path
from typing import Any

import pytest

from anamnema.database_install import (
    MARKER,
    DatabaseInstaller,
    DatabaseTargets,
    Ran,
    Receipt,
    database_policy,
    neo4j_config,
)
from anamnema.setup_config import SetupError

FINGERPRINT = "ABCDEF0123456789ABCDEF0123456789ABCDEF01"
DEFAULT_PASSWORD = database_policy().neo4j.default_password
SHIPPED = "#server.default_listen_address=0.0.0.0\nserver.memory.heap.max_size=1g\n"


class Host:
    """A fake Debian host: records every command, answers like the real tools would."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.installed: set[str] = set()
        self.paths: set[str] = set()
        self.data = False
        self.fail: set[str] = set()
        self.neo4j_password = DEFAULT_PASSWORD
        self.listen_after = 0
        self.probes = 0
        self.accounts: dict[str, int] = {}

    def __call__(
        self, argv: list[str], stdin: bytes | None, timeout: float, env: dict[str, str] | None
    ) -> Ran:
        self.calls.append({"argv": argv, "stdin": stdin or b"", "env": env or {}})
        verb = next((a for a in argv if a not in ("sudo", "-n", "env")), "")
        if any(tag in " ".join(argv) for tag in self.fail):
            return Ran(1, b"")
        if verb == "curl":
            return Ran(0, b"-----BEGIN PGP PUBLIC KEY BLOCK-----")
        if argv[:2] == ["gpg", "--show-keys"]:
            return Ran(0, f"pub:x\nfpr:::::::::{FINGERPRINT}:\n".encode())
        if argv[:2] == ["gpg", "--dearmor"]:
            return Ran(0, b"binary-key")
        if verb == "install":
            self.paths.add(argv[-1])
        if "DEBIAN_FRONTEND=noninteractive" in argv:
            self.installed |= {a.split("=")[0] for a in argv if a.startswith(("mongodb", "neo4j"))}
            if any(a.startswith("mongodb") for a in argv):
                self.accounts.setdefault("mongodb", 117)
        if verb == "useradd":
            # Debian useradd: exit 9 when the name is already in use, nothing changed.
            if argv[-1] in self.accounts:
                return Ran(9, b"")
            self.accounts[argv[-1]] = 117
        if verb == "userdel":
            self.accounts.pop(argv[-1], None)
        if verb == "cat":
            return Ran(0, SHIPPED.encode())
        if verb == "mongosh":
            return Ran(0, f"{MARKER}\n".encode())
        if verb == "cypher-shell":
            given = (env or {}).get("NEO4J_PASSWORD")
            query = (stdin or b"").decode()
            if given != self.neo4j_password:
                return Ran(1, b"")
            if query.startswith("ALTER CURRENT USER"):
                self.neo4j_password = query.split("TO '", 1)[1].split("'", 1)[0]
            return Ran(0, f"{MARKER}\n".encode())
        return Ran(0, b"")

    def package_installed(self, name: str) -> bool:
        return name in self.installed

    def exists(self, path: Path) -> bool:
        return str(path) in self.paths

    def nonempty_directory(self, path: Path) -> bool:
        return self.data

    def account_uid(self, name: str) -> int | None:
        return self.accounts.get(name)

    def listening(self, host: str, port: int) -> bool:
        self.probes += 1
        return host == "127.0.0.1" and self.probes > self.listen_after


class Vault:
    def __init__(self) -> None:
        self.values: dict[tuple[str, str], str] = {}
        self.order: list[str] = []

    def lookup(self, entry: str, field: str) -> str:
        if (entry, field) not in self.values:
            raise SetupError("absent")
        return self.values[(entry, field)]

    def store(self, entry: str, field: str, value: str) -> None:
        self.values[(entry, field)] = value
        self.order.append(f"{entry}:{field}")

    def clear(self, entry: str, field: str) -> bool:
        return self.values.pop((entry, field), None) is not None


GRAPH_CREDENTIAL_FIELD = "password"  # the keyring field that holds the graph login
TARGETS = DatabaseTargets(
    mongo_port=27017,
    neo4j_port=7687,
    archive_database="anamnema",
    archive_entry="archive/mongodb",
    archive_field="uri",
    graph_entry="graph/neo4j",
    graph_user_field="user",
    graph_password_field=GRAPH_CREDENTIAL_FIELD,
)


@pytest.fixture
def setup(tmp_path: Path) -> tuple[DatabaseInstaller, Host, Vault]:
    policy = database_policy()
    policy = policy.model_copy(
        update={
            "mongodb": policy.mongodb.model_copy(update={"key_fingerprint": FINGERPRINT}),
            "neo4j": policy.neo4j.model_copy(update={"key_fingerprint": FINGERPRINT}),
        }
    )
    host, vault = Host(), Vault()
    return DatabaseInstaller(policy, TARGETS, host, host, vault, tmp_path / "state"), host, vault


def _argv_text(host: Host) -> str:
    return " ".join(" ".join(call["argv"]) for call in host.calls)


def test_mongodb_installs_configured_first_with_starts_held_and_no_secret_in_argv(setup):
    installer, host, vault = setup
    assert installer.plan()["mongodb"]["state"] == "absent"
    result = installer.apply("mongodb")
    assert result["complete"] is True
    order = [" ".join(c["argv"][2:]) for c in host.calls]
    config_at = next(i for i, o in enumerate(order) if o.endswith("/etc/mongod.conf"))
    mask_at = order.index("systemctl mask mongod.service")
    install_at = next(i for i, o in enumerate(order) if "apt-get install" in o)
    unmask_at = order.index("systemctl unmask mongod.service")
    start_at = order.index("systemctl enable --now mongod.service")
    assert config_at < mask_at < install_at < unmask_at < start_at
    config = next(c["stdin"] for c in host.calls if c["argv"][-1] == "/etc/mongod.conf")
    assert b"bindIp: 127.0.0.1" in config
    assert b"authorization: enabled" in config
    install = next(c["argv"] for c in host.calls if "DEBIAN_FRONTEND=noninteractive" in c["argv"])
    assert "Dpkg::Options::=--force-confold" in install
    for value in vault.values.values():
        assert value.split("@")[0].split(":")[-1] not in _argv_text(host)
    assert vault.order == ["archive/mongodb-admin:password", "archive/mongodb:uri"]
    uri = vault.values[("archive/mongodb", "uri")]
    assert uri.startswith("mongodb://anamnema:")
    assert uri.endswith("@127.0.0.1:27017/anamnema")
    assert installer.plan()["mongodb"] == {
        "state": "managed",
        "steps": [],
        "complete": True,
        "keyring_entries": ["archive/mongodb:uri", "archive/mongodb-admin:password"],
    }


def test_an_interrupted_bootstrap_resumes_there_with_the_same_secrets(setup):
    installer, host, vault = setup
    host.fail = {"mongosh"}
    with pytest.raises(SetupError, match="bootstrap failed"):
        installer.apply("mongodb")
    stored = dict(vault.values)
    host.fail = set()
    before = len(host.calls)
    assert installer.apply("mongodb")["complete"] is True
    resumed = [c["argv"][0] for c in host.calls[before:]]
    assert resumed == ["mongosh", "mongosh"]
    assert vault.values == stored


def test_an_existing_unmanaged_install_or_data_is_refused_untouched(setup):
    installer, host, _vault = setup
    host.data = True
    assert installer.plan()["mongodb"]["state"] == "foreign"
    with pytest.raises(SetupError, match="refused untouched"):
        installer.apply("mongodb")
    assert host.calls == []


def test_an_unpinned_or_different_signing_key_is_refused(setup, tmp_path):
    installer, host, _vault = setup
    installer.policy = installer.policy.model_copy(
        update={"mongodb": installer.policy.mongodb.model_copy(update={"key_fingerprint": "00"})}
    )
    with pytest.raises(SetupError, match="differs from the pinned"):
        installer.apply("mongodb")
    shipped = database_policy()
    empty = shipped.model_copy(
        update={"mongodb": shipped.mongodb.model_copy(update={"key_fingerprint": ""})}
    )
    unpinned = DatabaseInstaller(empty, TARGETS, host, host, setup[2], tmp_path / "s2")
    with pytest.raises(SetupError, match="not pinned"):
        unpinned.apply("mongodb")


def test_neo4j_first_login_changes_the_default_password_on_stdin_only(setup):
    installer, host, vault = setup
    assert installer.apply("neo4j")["complete"] is True
    password = vault.values[("graph/neo4j", "password")]
    assert vault.values[("graph/neo4j", "user")] == "neo4j"
    assert host.neo4j_password == password
    assert password not in _argv_text(host)
    changes = [c for c in host.calls if c["stdin"].startswith(b"ALTER CURRENT USER")]
    assert len(changes) == 1
    assert changes[0]["env"]["NEO4J_PASSWORD"] == DEFAULT_PASSWORD
    written = next(
        c["stdin"]
        for c in host.calls
        if c["argv"][-1] == "/etc/neo4j/neo4j.conf" and "install" in c["argv"]
    )
    assert b"server.bolt.listen_address=127.0.0.1:7687" in written
    assert b"server.memory.heap.max_size=1g" in written
    assert b"0.0.0.0" not in written


def test_a_replayed_neo4j_bootstrap_does_not_change_the_password_twice(setup):
    installer, host, vault = setup
    host.fail = {"neo4j.service"}
    with pytest.raises(SetupError):
        installer.apply("neo4j")
    host.fail = set()
    installer.apply("neo4j")
    host.calls.clear()
    receipt_path = installer.state / "neo4j.json"
    receipt = Receipt.model_validate_json(receipt_path.read_text(encoding="utf-8"))
    replayed = receipt.model_copy(
        update={"done": tuple(step for step in receipt.done if step != "bootstrap")}
    )
    receipt_path.write_text(replayed.model_dump_json(), encoding="utf-8")
    installer.apply("neo4j")  # the bootstrap step runs again, now through the public path
    assert not any(c["stdin"].startswith(b"ALTER") for c in host.calls)
    assert host.neo4j_password == vault.values[("graph/neo4j", "password")]


def test_neo4j_config_keeps_other_settings_and_replaces_the_listener():
    text = neo4j_config(SHIPPED + "server.http.enabled=true\n", TARGETS)
    assert "server.http.enabled=true" not in text
    assert "server.http.enabled=false" in text
    assert text.count("server.default_listen_address=") == 1


def test_a_receipt_made_for_other_settings_is_refused(setup, tmp_path):
    installer, host, vault = setup
    installer.apply("mongodb")
    moved = TARGETS.model_copy(update={"mongo_port": 27018})
    other = DatabaseInstaller(installer.policy, moved, host, host, vault, installer.state)
    host.calls.clear()
    with pytest.raises(SetupError, match="other settings"):
        other.apply("mongodb")
    assert host.calls == []


def test_a_completed_install_verifies_the_login_again_on_replay(setup):
    installer, host, _vault = setup
    installer.apply("mongodb")
    host.calls.clear()
    assert installer.apply("mongodb")["complete"] is True
    assert [c["argv"][0] for c in host.calls] == ["mongosh"]
    host.fail = {"mongosh"}
    with pytest.raises(SetupError, match="login check failed"):
        installer.apply("mongodb")


def test_a_lookup_failure_after_the_secrets_step_never_regenerates(setup):
    installer, host, vault = setup
    host.fail = {"mongosh"}
    with pytest.raises(SetupError):
        installer.apply("mongodb")
    stored = dict(vault.values)
    vault.values.clear()  # a locked keyring answers like a missing entry
    host.fail = set()
    with pytest.raises(SetupError, match="never regenerated"):
        installer.apply("mongodb")
    assert vault.order.count("archive/mongodb:uri") == 1
    assert stored


def test_an_admin_unit_override_counts_as_an_existing_install(setup):
    installer, host, _vault = setup
    host.paths.add("/etc/systemd/system/mongod.service")
    with pytest.raises(SetupError, match="refused untouched"):
        installer.apply("mongodb")


@pytest.mark.parametrize(
    "uri",
    [
        "mongodb://someone:pw@127.0.0.1:27017/anamnema",
        "mongodb://anamnema:pw@127.0.0.1:27018/anamnema",
        "mongodb://anamnema:pw@127.0.0.1:27017/other",
        "mongodb://anamnema:pw@127.0.0.1:27017/anamnema?authSource=admin",
        "mongodb://anamnema:pw@10.0.0.5:27017/anamnema",
    ],
)
def test_a_stored_uri_for_another_target_is_refused(setup, uri):
    installer, _host, vault = setup
    vault.values[("archive/mongodb", "uri")] = uri
    with pytest.raises(SetupError, match="another user, host, port or database"):
        installer.apply("mongodb")


def test_a_percent_encoded_stored_password_is_decoded_by_the_parser(setup):
    installer, host, vault = setup
    vault.values[("archive/mongodb", "uri")] = (
        "mongodb://anamnema:a%2Fb%40c@127.0.0.1:27017/anamnema"
    )
    installer.apply("mongodb")
    scripts = [c["stdin"].decode() for c in host.calls if c["argv"][0] == "mongosh"]
    assert '"q": "a/b@c"' in scripts[0]


def test_mongosh_reads_its_script_as_one_file_with_no_statement_split_across_lines(setup):
    installer, host, _vault = setup
    installer.apply("mongodb")
    calls = [c for c in host.calls if c["argv"][0] == "mongosh"]
    assert calls
    assert all(c["argv"][-2:] == ["--file", "/dev/stdin"] for c in calls)
    for call in calls:
        lines = call["stdin"].decode().splitlines()
        assert not any(line.lstrip().startswith("else") for line in lines)


def test_provenance_text_is_not_bound_but_every_pin_is(setup, tmp_path):
    installer, host, vault = setup
    policy = installer.policy

    def other(**source: Any) -> DatabaseInstaller:
        changed = policy.model_copy(update={"mongodb": policy.mongodb.model_copy(update=source)})
        return DatabaseInstaller(changed, TARGETS, host, host, vault, tmp_path / "x")

    assert other(key_provenance="another description").inputs == installer.inputs
    assert other(key_fingerprint="00" * 20).inputs != installer.inputs
    assert other(key_url="https://example.invalid/k.asc").inputs != installer.inputs


def test_bootstrap_waits_for_the_loopback_listener_after_start(setup):
    installer, host, _vault = setup
    host.listen_after = 3
    slept: list[float] = []
    installer.sleep = slept.append
    assert installer.apply("neo4j")["complete"] is True
    assert len(slept) == 3
    assert host.neo4j_password != DEFAULT_PASSWORD


def test_a_listener_that_never_opens_stops_at_start_with_the_receipt_kept(setup):
    installer, host, _vault = setup
    host.listen_after = 10**9
    ticks = iter(range(0, 10**6, 30))
    installer.clock = lambda: float(next(ticks))
    installer.sleep = lambda _s: None
    with pytest.raises(SetupError, match="is not listening"):
        installer.apply("neo4j")
    assert installer.plan()["neo4j"]["steps"][0] == "start"
    assert not any(c["argv"][0] == "cypher-shell" for c in host.calls)


def test_timing_bounds_are_not_bound_inputs(setup, tmp_path):
    installer, host, vault = setup
    slower = installer.policy.model_copy(update={"ready_wait_seconds": 999.0})
    other = DatabaseInstaller(slower, TARGETS, host, host, vault, tmp_path / "y")
    assert other.inputs == installer.inputs


def test_remove_stops_the_database_and_deletes_its_files_credentials_and_receipt(setup):
    installer, host, vault = setup
    installer.apply("mongodb")
    host.installed.add(installer.policy.mongodb.package_probe)
    before = len(host.calls)
    result = installer.remove("mongodb")
    assert result == {"database": "mongodb", "removed": True, "credentials_cleared": 2}
    removal = [" ".join(c["argv"][2:]) for c in host.calls[before:]]
    assert removal[:2] == [
        "systemctl disable --now mongod.service",
        "systemctl unmask mongod.service",
    ]
    policy = installer.policy.mongodb
    assert removal[2] == " ".join(
        [
            "rm -rf --one-file-system --",
            str(policy.data_directory),
            str(policy.config_file),
            str(policy.keyring),
            str(policy.source_file),
            "/var/log/mongodb",
        ]
    )
    assert removal[3] == "userdel -- mongodb"
    assert host.accounts == {}
    assert vault.values == {}
    assert not (installer.state / "mongodb.json").exists()
    assert installer.remove("mongodb") == {"database": "mongodb", "removed": False}


def test_an_account_that_was_there_before_the_install_is_kept(setup):
    """Only an account the installation's package created goes (clean VM test of 0.3.0)."""
    installer, host, _vault = setup
    host.accounts["mongodb"] = 500
    installer.apply("mongodb")
    installer.remove("mongodb")
    assert host.accounts == {"mongodb": 500}
    assert not any(c["argv"][2:3] == ["userdel"] for c in host.calls)


def test_an_account_made_by_someone_after_a_failed_install_is_kept(setup):
    """Elian's review of e911326, finding 1: absence at the first receipt is not ownership."""
    installer, host, _vault = setup
    host.fail = {"curl"}
    with pytest.raises(SetupError):
        installer.apply("mongodb")
    host.accounts["mongodb"] = 501
    host.fail = set()
    installer.apply("mongodb")
    installer.remove("mongodb")
    assert host.accounts == {"mongodb": 501}
    assert not any(c["argv"][2:3] in (["userdel"], ["useradd"]) for c in host.calls)


def test_the_install_creates_the_account_itself_and_records_it_before_the_package(setup):
    """Elian's re-check of 1fa635b: ownership comes from our own creation, recorded at once."""
    installer, host, _vault = setup
    installer.apply("mongodb")
    verbs = [c["argv"][2] for c in host.calls if len(c["argv"]) > 2]
    assert verbs.index("useradd") < max(i for i, v in enumerate(verbs) if v == "env")
    receipt = Receipt.model_validate_json((installer.state / "mongodb.json").read_text())
    assert (receipt.account_name, receipt.account_uid) == ("mongodb", 117)


def test_a_failed_account_creation_stops_and_owns_nothing(setup):
    installer, host, _vault = setup
    host.fail = {"useradd"}
    with pytest.raises(SetupError, match="account creation"):
        installer.apply("mongodb")
    receipt = Receipt.model_validate_json((installer.state / "mongodb.json").read_text())
    assert receipt.account_uid is None


def test_an_account_the_creation_did_not_leave_behind_is_refused(setup, monkeypatch):
    installer, host, _vault = setup
    monkeypatch.setattr(host, "account_uid", lambda _name: None)
    with pytest.raises(SetupError, match="was not created; nothing owned"):
        installer.apply("mongodb")


def test_removal_deletes_the_recorded_account_not_the_policy_name(setup):
    """Elian's re-check, finding 2: the policy's name may change; the receipt's name counts."""
    installer, host, _vault = setup
    installer.apply("mongodb")
    host.accounts["other"] = 117
    renamed = installer.policy.mongodb.model_copy(update={"account": "other"})
    installer.policy = installer.policy.model_copy(update={"mongodb": renamed})
    installer.remove("mongodb")
    assert host.accounts == {"other": 117}


def test_an_account_replaced_after_the_install_is_kept(setup):
    installer, host, _vault = setup
    installer.apply("mongodb")
    host.accounts["mongodb"] = 900
    installer.remove("mongodb")
    assert host.accounts == {"mongodb": 900}


def test_an_account_already_gone_is_not_deleted_again(setup):
    installer, host, _vault = setup
    installer.apply("mongodb")
    host.accounts.clear()
    installer.remove("mongodb")
    assert not any(c["argv"][2:3] == ["userdel"] for c in host.calls)


def test_an_existing_leftover_folder_makes_the_database_foreign(setup):
    """Elian's finding 2: a pre-existing /var/log/mongodb is refused before any effect."""
    installer, host, _vault = setup
    host.paths.add("/var/log/mongodb")
    assert installer.plan()["mongodb"]["state"] == "foreign"
    with pytest.raises(SetupError, match="refused untouched"):
        installer.apply("mongodb")
    assert host.calls == []


def test_a_receipt_from_before_ownership_records_deletes_neither(setup):
    """Elian's finding 5: the new policy fields leave the bound inputs alone, so a receipt
    made by the previous version still matches, and it owns no account and no leftover."""
    installer, host, _vault = setup
    policy = installer.policy
    older = policy.model_copy(
        update={"mongodb": policy.mongodb.model_copy(update={"account": None, "leftovers": ()})}
    )
    assert DatabaseInstaller(older, TARGETS, host, host, _vault, installer.state).inputs == (
        installer.inputs
    )
    installer.apply("mongodb")
    receipt = installer.state / "mongodb.json"
    data = json.loads(receipt.read_text())
    data.pop("account_uid")
    data.pop("owned_leftovers")
    receipt.write_text(json.dumps(data))
    before = len(host.calls)
    installer.remove("mongodb")
    removal = [" ".join(c["argv"][2:]) for c in host.calls[before:]]
    assert not any("/var/log/mongodb" in line for line in removal)
    assert host.accounts == {"mongodb": 117}


def test_remove_without_a_receipt_or_state_touches_nothing(setup):
    installer, host, _vault = setup
    assert installer.remove("neo4j") == {"database": "neo4j", "removed": False}
    installer.state.mkdir(mode=0o700)
    assert installer.remove("neo4j") == {"database": "neo4j", "removed": False}
    assert host.calls == []


def test_a_failed_file_removal_keeps_the_receipt_for_a_rerun(setup):
    installer, host, vault = setup
    installer.apply("neo4j")
    host.fail = {"rm -rf"}
    with pytest.raises(SetupError, match="neo4j file removal failed"):
        installer.remove("neo4j")
    assert installer.plan()["neo4j"]["state"] == "managed"
    assert vault.values
    host.fail = set()
    assert installer.remove("neo4j")["removed"] is True


def test_remove_refuses_paths_too_shallow_to_delete_as_root(setup):
    installer, host, _vault = setup
    installer.apply("mongodb")
    shallow = installer.policy.mongodb.model_copy(update={"data_directory": Path("/var")})
    installer.policy = installer.policy.model_copy(update={"mongodb": shallow})
    before = len(host.calls)
    with pytest.raises(SetupError, match="too shallow"):
        installer.remove("mongodb")
    assert len(host.calls) == before


def test_remove_refuses_a_receipt_made_for_other_settings(setup):
    installer, host, vault = setup
    installer.apply("mongodb")
    receipt = installer.state / "mongodb.json"
    data = Receipt.model_validate_json(receipt.read_text()).model_copy(update={"inputs": "other"})
    receipt.write_text(data.model_dump_json())
    before = len(host.calls)
    with pytest.raises(SetupError, match="made for other settings; nothing removed"):
        installer.remove("mongodb")
    assert len(host.calls) == before
    assert vault.values


def test_a_failed_stop_keeps_the_data_and_the_receipt(setup):
    installer, host, vault = setup
    installer.apply("mongodb")
    host.installed.add(installer.policy.mongodb.package_probe)
    host.fail = {"disable --now"}
    with pytest.raises(SetupError, match="mongodb stop failed"):
        installer.remove("mongodb")
    assert not any("rm -rf" in " ".join(c["argv"]) for c in host.calls)
    assert (installer.state / "mongodb.json").exists()
    assert vault.values


def test_a_database_whose_package_is_gone_is_not_stopped(setup):
    installer, host, _vault = setup
    installer.apply("neo4j")
    host.installed.discard(installer.policy.neo4j.package_probe)
    before = len(host.calls)
    assert installer.remove("neo4j")["removed"] is True
    removal = [" ".join(c["argv"][2:]) for c in host.calls[before:]]
    assert not any(step.startswith("systemctl disable") for step in removal)


class Intents:
    def __init__(self) -> None:
        self.requests: list[str] = []

    def intend(self, request: str) -> list[str]:
        self.requests.append(request)
        return ["-o", f"Anamnema::Operation=anamnema-{request}"]


def test_each_database_install_saves_its_intent_before_apt_runs(setup):
    installer, host, _vault = setup
    intents = Intents()
    installer.packages = intents
    installer.apply("mongodb")
    installer.apply("neo4j")
    assert intents.requests == ["mongodb", "neo4j"]
    installs = [c["argv"] for c in host.calls if "DEBIAN_FRONTEND=noninteractive" in c["argv"]]
    assert "Anamnema::Operation=anamnema-mongodb" in installs[0]
    assert "Anamnema::Operation=anamnema-neo4j" in installs[1]


def test_gpg_and_mongosh_keep_their_files_in_the_installer_state(setup):
    """Run under the user's home they left ~/.gnupg and ~/.mongodb behind (VM test 0.3.0)."""
    installer, host, _vault = setup
    installer.apply("mongodb")
    tools = installer.state / "tools"
    for call in host.calls:
        if call["argv"][0] in ("gpg", "mongosh"):
            assert call["env"] == {"HOME": str(tools), "GNUPGHOME": str(tools / "gnupg")}
    assert (tools / "gnupg").is_dir()
    assert any(call["argv"][0] == "mongosh" for call in host.calls)


def test_an_e911326_receipt_is_accepted_and_owns_nothing(setup):
    """Elian's re-check of 1fa635b, finding 3: the parent's schema and hash, migrated."""
    installer, host, _vault = setup
    installer.apply("mongodb")
    receipt = installer.state / "mongodb.json"
    data = json.loads(receipt.read_text())
    for field in ("account_name", "account_uid", "owned_leftovers"):
        data.pop(field)
    legacy = {**data, "inputs": installer._legacy_inputs, "account_preexisting": False}  # pyright: ignore[reportPrivateUsage]
    receipt.write_text(json.dumps(legacy))
    assert installer.apply("mongodb")["complete"] is True
    receipt.write_text(json.dumps(legacy))
    before = len(host.calls)
    assert installer.remove("mongodb")["removed"] is True
    removal = [" ".join(c["argv"][2:]) for c in host.calls[before:]]
    assert not any("/var/log/mongodb" in line or "userdel" in line for line in removal)
    assert host.accounts == {"mongodb": 117}


def test_the_old_hash_without_the_parent_field_is_still_refused(setup):
    installer, _host, _vault = setup
    installer.apply("mongodb")
    receipt = installer.state / "mongodb.json"
    data = json.loads(receipt.read_text())
    data["inputs"] = installer._legacy_inputs  # pyright: ignore[reportPrivateUsage]
    receipt.write_text(json.dumps(data))
    with pytest.raises(SetupError, match="made for other settings"):
        installer.remove("mongodb")


def test_an_account_created_by_someone_between_probe_and_creation_is_not_owned(setup, monkeypatch):
    """Elian's re-check of 4b920b1: a competing creator wins after the absence probe; our
    useradd then fails on the existing name and nothing is recorded as owned."""
    installer, host, _vault = setup
    probe = host.account_uid
    calls = {"n": 0}

    def compete(name: str) -> int | None:
        calls["n"] += 1
        found = probe(name)
        if calls["n"] == 1 and found is None:
            host.accounts[name] = 501
            return None
        return found

    monkeypatch.setattr(host, "account_uid", compete)
    with pytest.raises(SetupError, match="account creation"):
        installer.apply("mongodb")
    receipt = Receipt.model_validate_json((installer.state / "mongodb.json").read_text())
    assert receipt.account_uid is None
    monkeypatch.setattr(host, "account_uid", probe)
    installer.apply("mongodb")
    installer.remove("mongodb")
    assert host.accounts == {"mongodb": 501}
