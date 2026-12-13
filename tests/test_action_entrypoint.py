"""Cold hook dispatch keeps the service out of a deadline-bound process."""

import sys
from pathlib import Path

import pytest

from anamnema import process_start
from anamnema.entrypoint import main
from anamnema.setup_config import SetupError


def test_cold_action_reports_configuration_error_without_importing_service(tmp_path: Path) -> None:
    probe = (
        "import sys; from anamnema.entrypoint import main; "
        "assert main(['action-hook','--deployment','absent']) == 0; "
        "assert 'anamnema.memory_service' not in sys.modules; "
        "assert 'anamnema.cli' not in sys.modules"
    )
    run = process_start.run(
        [sys.executable, "-c", probe],
        input="{}",
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=True,
    )
    assert "Lessons before this action skipped" in run.stdout


def test_other_commands_use_the_full_dispatcher(monkeypatch) -> None:
    monkeypatch.setattr("anamnema.cli.main", lambda argv: 17 if argv == ["doctor"] else 0)
    assert main(["doctor"]) == 17


@pytest.mark.parametrize(
    ("error", "code"), [(KeyboardInterrupt(), 130), (SetupError("invalid"), 2)]
)
def test_action_dispatch_reports_failure(monkeypatch, capsys, error, code) -> None:
    def fail(_args):
        raise error

    monkeypatch.setattr("anamnema.installed.complete", fail)
    assert main(["action-hook", "--deployment", "absent"]) == code
    assert '"error"' in capsys.readouterr().err
