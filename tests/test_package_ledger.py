"""Ownership comes from apt's own history: only the installer's requests by this user count."""

import gzip
import os
import pwd

import pytest

from anamnema.package_ledger import AptHistory
from anamnema.setup_config import SetupError

USER = pwd.getpwuid(os.getuid()).pw_name
PREREQUISITES = ("curl", "gpg", "git")
MONGODB = ("mongodb-org",)
NEO4J = ("neo4j=1:2026.10.2",)


def entry(
    command: str,
    installed: str,
    by: str = USER,
    key: str = "Install",
    at: str = "2026-12-05  08:00:00",
) -> str:
    return (
        f"Start-Date: {at}\n"
        f"Commandline: {command}\n"
        f"Requested-By: {by} (1000)\n"
        f"{key}: {installed}\n"
        "End-Date: 2026-12-05  08:00:09\n"
    )


REQUESTS = {"prerequisites": PREREQUISITES, "mongodb": MONGODB, "neo4j": NEO4J}
MONGO_INSTALLED = "mongodb-org:amd64 (9.0.1)"


def ledger(tmp_path, current: list[str], rotated: list[str] | None = None) -> AptHistory:
    folder = tmp_path / "apt"
    folder.mkdir(exist_ok=True)
    (folder / "history.log").write_text("\n" + "\n".join(current))
    if rotated is not None:
        with gzip.open(folder / "history.log.1.gz", "wt") as stream:
            stream.write("\n".join(rotated))
    (folder / "eipp.log.xz").write_bytes(b"ignored")
    return AptHistory(folder, tmp_path / "state", REQUESTS, 1 << 20)


def marked(apt: AptHistory, request: str) -> str:
    """The option words the installer puts into its command for this request."""
    return " ".join(apt.intend(request))


def test_the_marked_transactions_name_what_they_installed(tmp_path):
    apt = ledger(tmp_path, [])
    pre, mongo, neo = (marked(apt, r) for r in ("prerequisites", "mongodb", "neo4j"))
    current = [
        entry(
            f"apt-get install --assume-yes --no-install-recommends {pre} -- curl gpg git",
            "git:amd64 (1:2.47), liberror-perl:amd64 (0.17, automatic)",
        ),
        entry(
            f"apt-get install -y -o Dpkg::Options::=--force-confold {neo} neo4j=1:2026.10.2",
            "neo4j:all (1:2026.10.2), openjdk-21-jre-headless:amd64 (21.0.9, automatic)",
        ),
    ]
    rotated = [entry(f"apt-get install -y {mongo} mongodb-org", MONGO_INSTALLED)]
    assert ledger(tmp_path, current, rotated).added() == (
        "git",
        "liberror-perl",
        "mongodb-org",
        "neo4j",
        "openjdk-21-jre-headless",
    )


def test_an_unfulfilled_marker_never_adopts_a_later_manual_install(tmp_path):
    apt = ledger(tmp_path, [])
    marked(apt, "mongodb")  # saved, but the installer died before apt ran
    later = "2026-12-06  08:00:00"
    manual = entry("apt-get install -y mongodb-org", MONGO_INSTALLED, at=later)
    assert ledger(tmp_path, [manual]).added() == ()


def test_a_manual_install_running_at_the_same_second_is_never_adopted(tmp_path):
    apt = ledger(tmp_path, [])
    mongo = marked(apt, "mongodb")
    manual = entry("apt-get install -y mongodb-org", "manual-only:amd64 (1)")
    ours = entry(f"apt-get install -y {mongo} mongodb-org", MONGO_INSTALLED)
    assert ledger(tmp_path, [manual, ours]).added() == ("mongodb-org",)


@pytest.mark.parametrize(
    ("command", "by", "key"),
    [
        ("apt-get install -y {m} nvme-cli", USER, "Install"),
        ("apt-get install -y {m} curl gpg", USER, "Install"),
        ("apt-get install -y {m} mongodb-org", "someone-else", "Install"),
        ("apt-get install -y -o Anamnema::Operation=anamnema-forged mongodb-org", USER, "Install"),
        ("apt-get remove -y {m} mongodb-org", USER, "Remove"),
        ("apt install -y {m} mongodb-org", USER, "Install"),
    ],
)
def test_any_other_transaction_is_never_adopted(tmp_path, command, by, key):
    apt = ledger(tmp_path, [])
    found = entry(command.format(m=marked(apt, "mongodb")), MONGO_INSTALLED, by, key)
    assert ledger(tmp_path, [found]).added() == ()


def test_no_history_means_nothing_to_purge(tmp_path):
    apt = AptHistory(tmp_path / "absent", tmp_path / "state", REQUESTS, 1024)
    apt.intend("mongodb")
    assert apt.added() == ()


def test_markers_are_unique_kept_across_runs_and_checked(tmp_path):
    apt = AptHistory(tmp_path / "apt", tmp_path / "state", REQUESTS, 1024)
    first, second = apt.intend("mongodb"), apt.intend("mongodb")
    assert first[0] == "-o"
    assert first != second
    assert [intent.request for intent in apt._intents()] == ["mongodb", "mongodb"]
    with pytest.raises(SetupError, match="unknown apt request"):
        apt.intend("postgres")
    apt.record.write_text("{}")
    with pytest.raises(SetupError, match="intent record is invalid"):
        apt.added()


def test_a_relative_folder_and_an_oversized_log_are_refused(tmp_path):
    with pytest.raises(SetupError, match="must be absolute"):
        AptHistory(tmp_path.relative_to(tmp_path.anchor), tmp_path, REQUESTS, 1024)
    apt = ledger(tmp_path, ["x" * 4096])
    apt.intend("mongodb")
    apt.max_bytes = apt.record.stat().st_size  # the intents fit, the log does not
    with pytest.raises(SetupError, match="read bound"):
        apt.added()


def test_blank_blocks_and_a_trailing_separator_are_skipped(tmp_path):
    apt = ledger(tmp_path, [])
    mongo = marked(apt, "mongodb")
    ours = entry(f"apt-get install -y {mongo} mongodb-org", MONGO_INSTALLED + ", ")
    assert ledger(tmp_path, ["\n\n", ours]).added() == ("mongodb-org",)
