"""Worker unit values that carry a backslash, and a policy file that cannot load."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from anamnema.setup_config import SetupError
from anamnema.worker_unit import WorkerUnit, worker_unit_policy


def test_a_working_directory_with_a_backslash_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="backslashes or trailing whitespace"):
        WorkerUnit(
            description="fixture",
            command=("/fixture/executable",),
            cwd=tmp_path / "back\\slash",
            scope="user",
        )


def test_a_working_directory_with_trailing_whitespace_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="backslashes or trailing whitespace"):
        WorkerUnit(
            description="fixture",
            command=("/fixture/executable",),
            cwd=tmp_path / "space ",
            scope="user",
        )


def test_a_policy_file_that_is_missing_or_invalid_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="cannot be read or validated"):
        worker_unit_policy(tmp_path / "absent.json")
    invalid = tmp_path / "policy.json"
    invalid.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match="cannot be read or validated"):
        worker_unit_policy(invalid)
