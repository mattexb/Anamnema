"""Alignment feature 15: windows --around/--span, search --at, name sampling, model roles."""

import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from anamnema.cli import main
from anamnema.judge_config import JudgeConfig
from anamnema.naming_cli import sample_ids


def _row(text: str, **fields: object) -> dict[str, object]:
    return {
        "type": "user",
        "timestamp": "2026-01-01T00:00:00Z",
        "message": {"content": [{"type": "text", "text": text}]},
        **fields,
    }


def _windows(tmp_path: Path, *extra: str) -> dict[str, object]:
    rows = []
    for n in range(5):
        rows += [_row(f"turn {n}"), _row(f"summary {n}", isCompactSummary=True)]
    source = tmp_path / "source.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    argv = ["windows", "--file", str(source), "--instance", "a", "--session", "s", *extra]
    out = tmp_path / "out.json"
    with out.open("w", encoding="utf-8") as handle:
        stdout, sys.stdout = sys.stdout, handle
        try:
            assert main(argv) == 0
        finally:
            sys.stdout = stdout
    return json.loads(out.read_text(encoding="utf-8"))


def test_windows_around_one_keep_the_span_each_side(tmp_path: Path) -> None:
    every = _windows(tmp_path)["windows"]
    assert isinstance(every, list)
    assert len(every) == 5
    assert [w["first_line"] for w in every] == [1, 3, 5, 7, 9]
    middle = every[2]["key"]
    around = _windows(tmp_path, "--around", middle)["windows"]
    assert [w["key"] for w in around] == [w["key"] for w in every]  # packaged span 2
    one = _windows(tmp_path, "--around", every[0]["key"], "--span", "1")["windows"]
    assert [w["key"] for w in one] == [every[0]["key"], every[1]["key"]]
    assert (
        main(
            [
                "windows",
                "--file",
                str(tmp_path / "source.jsonl"),
                "--instance",
                "a",
                "--session",
                "s",
                "--around",
                "missing",
            ]
        )
        == 2
    )


def test_a_seeded_sample_draws_the_same_notes_again() -> None:
    ids = [f"n{i}" for i in range(20)]
    first = sample_ids(ids, 5, 7)
    assert first == sample_ids(ids, 5, 7)
    assert len(first) == 5
    assert first == sorted(first)
    assert sample_ids(ids[:3], 5, 7) == ["n0", "n1", "n2"]
    assert main(["name-notes", "--instance", "a", "--note", "n", "--sample", "2"]) == 2


def test_a_model_role_resolves_through_the_models_file(tmp_path: Path) -> None:
    roles = tmp_path / "models.json"
    roles.write_text(json.dumps({"light": "haiku", "strong": "opus"}), encoding="utf-8")
    base = {"executable": sys.executable, "cwd": str(tmp_path), "models": str(roles)}
    chosen = JudgeConfig.model_validate_json(json.dumps({**base, "model": "{model:light}"}))
    assert chosen.chosen_model == "haiku"
    assert chosen.model == "{model:light}"
    plain = JudgeConfig.model_validate_json(json.dumps({**base, "model": "sonnet"}))
    assert plain.chosen_model == "sonnet"
    undefined_role_json = json.dumps({**base, "model": "{model:middle}"})
    with pytest.raises(ValidationError, match="not defined"):
        JudgeConfig.model_validate_json(undefined_role_json)
    bare = {"executable": sys.executable, "cwd": str(tmp_path), "model": "{model:light}"}
    bare_config_json = json.dumps(bare)
    with pytest.raises(ValidationError, match="needs an absolute models file"):
        JudgeConfig.model_validate_json(bare_config_json)
