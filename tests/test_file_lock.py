"""The command line imports and runs without the POSIX file lock; only an operation that needs
the lock is refused there."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from anamnema.file_lock import exclusive
from anamnema.image_policy import image_policy
from anamnema.picture_transfer import UploadCommand, Uploads
from anamnema.setup_config import SetupError

WITHOUT_LOCK = (
    "import sys; sys.modules['fcntl'] = None; "
    "from anamnema.cli import main; "
    "raise SystemExit(main(['name-notes', '--instance', 'fixture', '--note', 'n1']))"
)


def test_the_command_line_imports_and_runs_a_command_without_the_lock() -> None:
    done = subprocess.run(  # noqa: S603 - this interpreter, a fixed program
        [sys.executable, "-c", WITHOUT_LOCK], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
    assert '"mode": "dry-run"' in done.stdout


def test_picture_staging_alone_is_refused_without_the_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "fcntl", None)
    uploads = Uploads(image_policy().model_copy(update={"root": tmp_path}), 4096)
    begin = UploadCommand(action="begin", upload="u1", size=10, sha256="a" * 64)
    with pytest.raises(SetupError, match="picture staging needs a POSIX file lock"):
        uploads.step("fixture", begin)
    with pytest.raises(SetupError, match="POSIX file lock"):
        with exclusive(tmp_path / ".lock", "anything"):
            pass


def test_the_lock_is_held_with_the_lock_present(tmp_path: Path) -> None:
    held: list[Any] = []
    with exclusive(tmp_path / ".lock", "a test"):
        held.append(True)
    assert held == [True] and (tmp_path / ".lock").is_file()
