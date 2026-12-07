"""User services: unsafe paths, a missing manager, damaged receipts and units, inactive units."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_user_services import installation as installation

from anamnema.setup_config import SetupError
from anamnema.user_services import UserServices


def services(tmp_path: Path, **changes) -> UserServices:
    values = {
        "units_directory": tmp_path / "units",
        "state_directory": tmp_path / "state",
        "systemctl": tmp_path / "systemctl",
        "command_seconds": 2.0,
        "max_state_bytes": 100000,
        "max_units": 4,
    }
    return UserServices(**{**values, **changes})


@pytest.mark.parametrize(
    "changes",
    [
        {"units_directory": Path("units")},
        {"state_directory": Path("/var/lib/../state")},
        {"systemctl": Path("systemctl")},
    ],
)
def test_service_paths_must_be_absolute_without_traversal(tmp_path, changes):
    with pytest.raises(ValidationError, match="absolute without traversal"):
        services(tmp_path, **changes)


@pytest.mark.parametrize(
    "units,state",
    [
        ("/home/fixture/both", "/home/fixture/both"),
        ("/home/fixture/units", "/home/fixture/units/receipts"),
        ("/home/fixture/state/units", "/home/fixture/state"),
    ],
)
def test_unit_and_receipt_directories_must_be_separate(tmp_path, units, state):
    with pytest.raises(ValidationError, match="must be separate"):
        services(tmp_path, units_directory=Path(units), state_directory=Path(state))


def test_a_manager_that_is_not_an_executable_file_is_refused_before_any_write(
    installation, tmp_path
):
    installer, units = installation
    installer.config = installer.config.model_copy(update={"systemctl": tmp_path / "absent"})
    with pytest.raises(SetupError, match="manager executable is unavailable"):
        installer.apply(units)
    assert not installer.config.units_directory.exists()
    installer.config.systemctl.write_text("#!/bin/sh\n")
    installer.config.systemctl.chmod(0o600)
    with pytest.raises(SetupError, match="manager executable is unavailable"):
        installer.apply(units)


def test_a_units_directory_that_is_a_symlink_is_refused(installation, tmp_path):
    installer, units = installation
    real = tmp_path / "real-units"
    real.mkdir()
    installer.config.units_directory.symlink_to(real, target_is_directory=True)
    with pytest.raises(SetupError, match="cannot contain symlinks"):
        installer.apply(units)


def read_receipt(installer) -> dict:
    return json.loads(installer.receipt.read_text(encoding="utf-8"))


def write_receipt(installer, receipt: dict) -> None:
    installer.files.save(installer.receipt, json.dumps(receipt).encode("utf-8"))


def test_a_receipt_that_is_not_a_receipt_is_refused(installation):
    installer, units = installation
    installer.apply(units)
    installer.files.save(installer.receipt, b"{not a receipt")
    with pytest.raises(SetupError, match="receipt is invalid"):
        installer.apply(units)


def test_an_active_installation_has_nothing_to_roll_back(installation):
    installer, units = installation
    installer.apply(units)
    with pytest.raises(SetupError, match="no interrupted user service plan"):
        installer.rollback()


def test_a_removal_in_progress_must_finish_before_a_rollback_or_a_new_apply(installation):
    installer, units = installation
    installer.apply(units)
    write_receipt(installer, {**read_receipt(installer), "phase": "removing"})
    with pytest.raises(SetupError, match="finish user service remove"):
        installer.rollback()
    with pytest.raises(SetupError, match="finish explicit user service rollback or removal"):
        installer.apply(units)


def test_a_prepared_plan_cannot_be_removed_only_rolled_back(installation):
    installer, units = installation
    installer.apply(units)
    write_receipt(installer, {**read_receipt(installer), "phase": "prepared", "previous": {}})
    with pytest.raises(SetupError, match="--rollback-services"):
        installer.remove()


def test_an_owned_unit_that_cannot_be_decoded_is_not_replaced(installation):
    installer, units = installation
    installer.apply(units)
    unit = installer.config.units_directory / next(iter(units))
    unit.write_bytes(b"\xff\xfe not text")
    with pytest.raises(SetupError, match="cannot be decoded"):
        installer.apply(units)
    assert unit.read_bytes() == b"\xff\xfe not text"


def test_an_unchanged_installation_whose_unit_went_inactive_says_so(installation):
    installer, units = installation
    installer.apply(units)
    (installer.config.systemctl.parent / "fail").write_text("1")
    with pytest.raises(SetupError, match="owned user service is inactive"):
        installer.apply(units)


def test_installation_as_root_is_refused_before_any_file_or_command(installation, monkeypatch):
    installer, units = installation
    monkeypatch.setattr("anamnema.user_services.os.getuid", lambda: 0)
    with pytest.raises(SetupError, match="must not run as root"):
        installer.apply(units)
    assert not installer.config.units_directory.exists()
    assert not (installer.config.systemctl.parent / "calls").exists()
