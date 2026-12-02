"""``process --apply`` in this process: refused setups, an empty window and a model credential."""

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from test_extraction import imported
from test_extraction import workflow as workflow

from anamnema.cli import main


def _arguments(workflow: Any, **options: str) -> list[str]:
    args = list(workflow["args"])
    for name, value in options.items():
        args[args.index("--" + name.replace("_", "-")) + 1] = value
    return [*args, "--apply"]


def _error(capsys: pytest.CaptureFixture[str]) -> str:
    return str(json.loads(capsys.readouterr().err)["error"])


@pytest.mark.parametrize("backend", ["api", "cuda"])
def test_a_backend_other_than_the_local_ones_is_refused_before_any_access(
    workflow: Any, backend: str, capsys: pytest.CaptureFixture[str]
) -> None:
    workflow["setup"]["backend"] = backend
    workflow["setup_path"].write_text(json.dumps(workflow["setup"]), encoding="utf-8")
    workflow["keyring"].unlink()
    assert main(_arguments(workflow)) == 2
    assert "local CPU/Vulkan" in _error(capsys)
    assert workflow["model"].requests == []


def test_result_collections_cannot_be_the_archive_collections(
    workflow: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    workflow["execution"]["chunks_collection"] = "conversations"
    workflow["execution_path"].write_text(json.dumps(workflow["execution"]), encoding="utf-8")
    workflow["keyring"].unlink()
    assert main(_arguments(workflow)) == 2
    assert "overlap archive" in _error(capsys)
    assert workflow["db"].conversations.count_documents({}) == 0


def test_the_model_must_be_an_explicit_regular_file(
    workflow: Any, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    workflow["keyring"].unlink()
    absent = str(tmp_path / "absent.gguf")
    assert main(_arguments(workflow, model_file=absent)) == 2
    assert "explicit regular model file" in _error(capsys)
    link = tmp_path / "link.gguf"
    link.symlink_to(workflow["model"].model_file)
    assert main(_arguments(workflow, model_file=str(link))) == 2
    assert "explicit regular model file" in _error(capsys)
    assert workflow["model"].requests == []


def test_a_window_with_nothing_to_extract_never_contacts_the_model(
    workflow: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    row = {"type": "user", "timestamp": "2026-01-01", "isMeta": True, "message": "host context"}
    workflow["source"].write_text(json.dumps(row), encoding="utf-8")
    imported(workflow)
    assert main(_arguments(workflow)) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["archive_verified"] is True
    assert report["notes_generated"] is False
    assert report["model_calls"] == 0
    assert workflow["model"].requests == []


def test_the_model_credential_comes_from_the_keyring_and_is_never_stored(
    workflow: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    imported(workflow)
    credential = "fixture-model-credential"
    host, port = workflow["db"].client.address
    workflow["keyring"].write_text(
        f"#!{sys.executable}\nimport sys\n"
        f"sys.stdout.write({credential!r} if 'models/notes' in sys.argv else 'mongodb://{host}:{port}')\n",
        encoding="utf-8",
    )
    workflow["execution"].update(
        model_keyring_entry="models/notes", model_keyring_field="credential"
    )
    workflow["execution_path"].write_text(json.dumps(workflow["execution"]), encoding="utf-8")
    assert main(_arguments(workflow)) == 0
    output = capsys.readouterr()
    assert credential not in output.out + output.err
    assert workflow["model"].headers
    assert all(h.get("Authorization") == "Bearer " + credential for h in workflow["model"].headers)
    assert credential not in json.dumps(list(workflow["db"].notes_chunks.find()))
