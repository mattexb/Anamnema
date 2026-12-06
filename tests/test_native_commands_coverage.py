"""Native runner and probe refusals, and the unreadable-directory answer."""

import os
import stat
import sys
from pathlib import Path

import pytest

from anamnema.native_commands import NativeCommandPolicy, NativeProbe, NativeRunner
from anamnema.setup_config import SetupError

POLICY = NativeCommandPolicy(
    max_output_bytes=1048576,
    max_input_bytes=1048576,
    read_chunk_bytes=65536,
    timeout_seconds=2.0,
)


def test_a_relative_working_directory_is_refused() -> None:
    relative_cwd = Path("relative")
    with pytest.raises(SetupError, match="must be absolute"):
        NativeRunner(relative_cwd, POLICY)


def test_a_deadline_outside_the_policy_is_refused(tmp_path: Path) -> None:
    runner = NativeRunner(tmp_path, POLICY)
    for deadline in (0, -1.0, 2.5):
        with pytest.raises(SetupError, match="deadline exceeds"):
            runner([sys.executable, "-c", "pass"], None, deadline, None)


def test_a_relative_package_tool_is_refused(tmp_path: Path) -> None:
    tmp_runner = NativeRunner(tmp_path, POLICY)
    relative_tool = Path("dpkg-query")
    with pytest.raises(SetupError, match="must be absolute"):
        NativeProbe(tmp_runner, relative_tool)


def test_the_package_probe_reports_installed_or_not_and_refuses_odd_exits(tmp_path: Path) -> None:
    runner = NativeRunner(tmp_path, POLICY)
    installed = tmp_path / "dpkg-installed"
    installed.write_text("#!/bin/sh\nprintf installed\n")
    absent = tmp_path / "dpkg-absent"
    absent.write_text("#!/bin/sh\nexit 1\n")
    broken = tmp_path / "dpkg-broken"
    broken.write_text("#!/bin/sh\nexit 2\n")
    for tool in (installed, absent, broken):
        tool.chmod(0o755)
    assert NativeProbe(runner, installed).package_installed("anything")
    assert not NativeProbe(runner, absent).package_installed("anything")
    broken_probe = NativeProbe(runner, broken)
    with pytest.raises(SetupError, match="cannot be inspected"):
        broken_probe.package_installed("anything")


def test_the_listener_probe_accepts_only_a_valid_loopback_endpoint(tmp_path: Path) -> None:
    probe = NativeProbe(NativeRunner(tmp_path, POLICY), tmp_path / "unused")
    for host, port in (("192.168.0.1", 80), ("127.0.0.1", 0), ("127.0.0.1", 70000)):
        with pytest.raises(SetupError, match="IPv4 loopback endpoint"):
            probe.listening(host, port)
    assert probe.exists(tmp_path)


def test_a_file_where_a_directory_is_expected_counts_as_present(tmp_path: Path) -> None:
    probe = NativeProbe(NativeRunner(tmp_path, POLICY), tmp_path / "unused")
    plain = tmp_path / "plain-file"
    plain.write_text("x")
    assert probe.nonempty_directory(plain)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read any directory")
def test_an_unreadable_directory_counts_as_present(tmp_path: Path) -> None:
    probe = NativeProbe(NativeRunner(tmp_path, POLICY), tmp_path / "unused")
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0)
    try:
        assert probe.nonempty_directory(locked)
    finally:
        locked.chmod(stat.S_IRWXU)


def test_the_package_list_keeps_only_installed_packages(tmp_path: Path) -> None:
    runner = NativeRunner(tmp_path, POLICY)
    listing = tmp_path / "dpkg-list"
    listing.write_text(
        "#!/bin/sh\nprintf 'installed bash\\nconfig-files oldpkg\\ninstalled curl\\nodd\\n'\n"
    )
    broken = tmp_path / "dpkg-list-broken"
    broken.write_text("#!/bin/sh\nexit 2\n")
    for tool in (listing, broken):
        tool.chmod(0o755)
    assert NativeProbe(runner, listing).installed_packages() == {"bash", "curl"}
    with pytest.raises(SetupError, match="package list cannot be inspected"):
        NativeProbe(runner, broken).installed_packages()


def test_the_account_probe_reads_the_user_database(tmp_path: Path) -> None:
    probe = NativeProbe(NativeRunner(tmp_path, POLICY), Path("/usr/bin/dpkg-query"))
    assert probe.account_uid("root") == 0
    assert probe.account_uid("anamnema-no-such-account") is None
