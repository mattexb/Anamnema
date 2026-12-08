"""The service folders the installation brought into the home go with it, and only those."""

from pathlib import Path

import pytest

from anamnema import home_folders
from anamnema.setup_config import SetupError


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "home"
    folder.mkdir()
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    return folder


def test_the_missing_folders_are_recorded_once_and_removed_while_empty(home: Path) -> None:
    (home / ".config").mkdir()
    (home / ".local" / "share").mkdir(parents=True)
    units = home / ".config" / "systemd" / "user"
    state = home / ".local" / "state" / "anamnema"
    home_folders.record(state, (units, home_folders.timer_folder()))
    units.mkdir(parents=True)
    home_folders.timer_folder().mkdir(parents=True)
    # A replay keeps the first note: by now the folders exist.
    home_folders.record(state, (units, home_folders.timer_folder()))
    removed = home_folders.remove_created(state)
    assert str(units) in removed
    assert str(home / ".config" / "systemd") in removed
    assert str(home / ".local" / "share" / "systemd") in removed
    assert (home / ".config").is_dir()
    assert (home / ".local" / "share").is_dir()
    assert not (home / ".config" / "systemd").exists()


def test_a_folder_that_was_there_or_holds_anything_stays(home: Path) -> None:
    units = home / ".config" / "systemd" / "user"
    units.mkdir(parents=True)
    state = home / "state"
    home_folders.record(state, (units, home_folders.timer_folder()))
    home_folders.timer_folder().mkdir(parents=True)
    (home_folders.timer_folder() / "stamp-someone-else.timer").touch()
    assert home_folders.remove_created(state) == []
    assert units.is_dir()
    assert home_folders.timer_folder().is_dir()


def test_the_data_home_of_the_environment_is_used(home: Path, monkeypatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "data"))
    assert home_folders.timer_folder() == home / "data" / "systemd" / "timers"


def test_no_record_removes_nothing(home: Path) -> None:
    assert home_folders.remove_created(home / "state") == []


def test_a_relative_or_climbing_target_is_refused(home: Path) -> None:
    for target in (Path("relative"), home / ".." / "elsewhere"):
        with pytest.raises(SetupError, match="absolute without traversal"):
            home_folders.missing((target,))


def test_folders_outside_the_home_are_never_recorded(home: Path, tmp_path: Path) -> None:
    assert home_folders.missing((tmp_path / "outside" / "units",)) == []


def test_a_damaged_or_foreign_record_removes_nothing(home: Path, tmp_path: Path) -> None:
    state = home / "state"
    (state / home_folders.RECORD_FOLDER).mkdir(mode=0o700, parents=True)
    record = state / home_folders.RECORD_FOLDER / home_folders.RECORD_NAME
    record.write_text("{not json", encoding="utf-8")
    record.chmod(0o600)
    with pytest.raises(SetupError, match="record is invalid"):
        home_folders.remove_created(state)
    record.write_text(f'["{tmp_path / "outside"}"]', encoding="utf-8")
    with pytest.raises(SetupError, match="outside the home"):
        home_folders.remove_created(state)


def test_targets_sharing_a_missing_parent_record_it_once(home: Path) -> None:
    base = home / ".config" / "systemd"
    found = home_folders.missing((base / "user", base / "other"))
    assert found.count(base) == 1
    assert found.count(home / ".config") == 1


def test_a_data_home_linked_outside_is_never_recorded_nor_removed(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Elian's review of e911326, finding 4: XDG_DATA_HOME through a link to outside."""
    outside = tmp_path / "outside"
    outside.mkdir()
    (home / "linked").symlink_to(outside)
    monkeypatch.setenv("XDG_DATA_HOME", str(home / "linked"))
    state = home / "state"
    home_folders.record(state, (home_folders.timer_folder(),))
    (outside / "systemd" / "timers").mkdir(parents=True)
    assert home_folders.remove_created(state) == []
    assert (outside / "systemd" / "timers").is_dir()


def test_a_record_that_now_crosses_a_link_removes_nothing(home: Path, tmp_path: Path) -> None:
    """Every candidate is checked before the first removal, ancestors included."""
    state = home / "state"
    kept = home / ".config" / "systemd" / "user"
    linked = home / "data" / "systemd" / "timers"
    home_folders.record(state, (kept, linked))
    kept.mkdir(parents=True)
    outside = tmp_path / "outside"
    (outside / "systemd" / "timers").mkdir(parents=True)
    (home / "data").symlink_to(outside)
    with pytest.raises(SetupError, match="outside the home"):
        home_folders.remove_created(state)
    assert kept.is_dir()
    assert (outside / "systemd" / "timers").is_dir()


def test_a_linked_home_or_the_home_itself_is_never_inside(
    home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not home_folders.inside_home(home)
    linked_home = tmp_path / "linked-home"
    linked_home.symlink_to(home)
    monkeypatch.setenv("HOME", str(linked_home))
    assert not home_folders.inside_home(linked_home / ".config")
