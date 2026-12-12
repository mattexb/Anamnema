"""The clean command: the default subjects, a mark undone, and a pass judged by a real model."""

import argparse
from pathlib import Path
from typing import Any

from test_note_clean import stored as stored

from anamnema.merge_policy import merge_policy
from anamnema.retrieval_config import load_retrieval
from anamnema.setup_config import Endpoint, load_config

CHARACTERS = load_retrieval().characters_per_token


def command(instance: str, **given: Any) -> argparse.Namespace:
    fields: dict[str, Any] = {
        "instance": instance,
        "apply": False,
        "list": False,
        "undo": None,
        "reason": None,
        "subject": ["note:old", "note:new"],
        "clean_config": None,
        "merge_config": None,
        "merge_model_file": None,
        "extraction_config": None,
        "config": None,
        "archive_config": None,
    }
    return argparse.Namespace(**{**fields, **given})


def enabled_merge(tmp_path: Path) -> Path:
    path = tmp_path / "merge.json"
    path.write_text(merge_policy().model_copy(update={"enabled": True}).model_dump_json())
    return path


def setup_file(tmp_path: Path, service: Any) -> Path:
    setup = load_config()
    services = setup.services.model_copy(
        update={"notes": Endpoint(host="127.0.0.1", port=service.port)}
    )
    path = tmp_path / "setup.json"
    path.write_text(
        setup.model_copy(update={"backend": "cpu", "services": services}).model_dump_json()
    )
    return path
