"""Archive policy validation and explicit configuration selection."""

import json
from pathlib import Path

import pytest

from anamnema.ingest_config import archive_settings
from anamnema.setup_config import SetupError


@pytest.mark.parametrize("problem", ["missing", "duplicate", "empty"])
def test_collection_contract_is_complete_and_distinct(tmp_path: Path, problem: str) -> None:
    raw = archive_settings().model_dump(mode="json")
    if problem == "missing":
        raw["collections"].pop("receipt")
    elif problem == "duplicate":
        raw["collections"]["receipt"] = raw["collections"]["conversation"]
    else:
        raw["collections"]["receipt"] = ""
    path = tmp_path / "archive.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(SetupError, match="validated"):
        archive_settings(path)


def test_explicit_archive_policy_roundtrip(tmp_path: Path) -> None:
    config = archive_settings()
    path = tmp_path / "archive.json"
    path.write_text(config.model_dump_json(), encoding="utf-8")
    assert archive_settings(path) == config
    with pytest.raises(SetupError):
        archive_settings(tmp_path / "missing")
