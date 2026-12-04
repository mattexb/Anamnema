"""The oddity report and its log (KinTools 0.13.0, task #198)."""

import argparse
import json
from pathlib import Path

import pytest
from test_turn_review_coverage import deployment

from anamnema import oddities
from anamnema.oddities import run_oddities, run_oddity
from anamnema.setup_config import SetupError
from anamnema.turn_review import turn_review_policy


def deployment_file(tmp_path: Path, **changes: object) -> Path:
    path = tmp_path / "deployment.json"
    path.write_text(deployment(tmp_path, **changes).model_dump_json(), encoding="utf-8")
    return path


def odd(path: Path, **given: object) -> argparse.Namespace:
    values = {"deployment": path, "session": None, "note": [], "review_policy": None, **given}
    return argparse.Namespace(**values)


def test_the_packaged_policy_turns_the_report_on() -> None:
    policy = turn_review_policy()
    assert policy.oddity_report is True
    assert policy.oddity_log_file == "oddities.jsonl"
    assert policy.oddity_session_env == "CLAUDE_CODE_SESSION_ID"


def test_an_oddity_is_appended_in_the_state_folder_and_never_rewrites_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "s-1")
    path = deployment_file(tmp_path)
    first = run_oddity(odd(path, kind="Delivered outdated", what="an outdated note", note=["n1"]))
    log = Path(first["log"])
    assert log == tmp_path / "s" / "oddities.jsonl"
    before = log.read_text(encoding="utf-8")
    run_oddity(odd(path, kind="wrong card", what="a card about the wrong person"))
    after = log.read_text(encoding="utf-8")
    assert after.startswith(before)
    kinds = [json.loads(line)["kind"] for line in after.splitlines()]
    assert kinds == ["delivered-outdated", "wrong-card"]
    assert first["logged"]["session"] == "s-1"
    assert first["logged"]["instance"] == "aura"


@pytest.mark.parametrize(("kind", "what"), [("", "x"), (" !! ", "x"), ("wrong card", " ")])
def test_an_oddity_needs_a_kind_and_what_happened(tmp_path: Path, kind: str, what: str) -> None:
    with pytest.raises(SetupError):
        run_oddity(odd(deployment_file(tmp_path), kind=kind, what=what))


def test_a_deployment_without_a_state_folder_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match="state_dir"):
        run_oddities(odd(deployment_file(tmp_path, state_dir=None)))


def test_the_summary_counts_by_kind_and_week_newest_first(tmp_path: Path) -> None:
    path = deployment_file(tmp_path)
    log = tmp_path / "s" / "oddities.jsonl"
    log.parent.mkdir(parents=True)
    rows = [
        {"at": "2026-11-24T10:00:00+00:00", "kind": "delivered-outdated", "what": "a"},
        {"at": "2026-12-03T10:00:00+00:00", "kind": "delivered-outdated", "what": "b"},
        {"at": "2026-12-03T11:00:00+00:00", "kind": "wrong-card", "what": "c"},
    ]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows) + "not json\n\n", encoding="utf-8")
    found = run_oddities(odd(path))
    assert found["total"] == 4
    assert found["by_kind"] == {"delivered-outdated": 2, "wrong-card": 1, "unreadable-line": 1}
    assert list(found["by_week"]) == ["undated", "2026-W49", "2026-W48"]


def test_the_question_names_the_command_and_the_reply_line() -> None:
    asked = oddities.prompt()
    assert asked.startswith("Memory: name anything the memory did oddly")
    assert "anamnema oddity --deployment FILE --kind" in asked
    assert "Nothing odd: write nothing about it" in asked


def test_a_missing_log_counts_nothing_and_a_non_object_line_is_skipped(tmp_path: Path) -> None:
    path = deployment_file(tmp_path)
    assert run_oddities(odd(path))["total"] == 0
    log = tmp_path / "s" / "oddities.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(
        '[1, 2]\n{"at": "2026-12-03T10:00:00+00:00", "kind": "k", "what": "w"}\n', encoding="utf-8"
    )
    assert run_oddities(odd(path))["by_kind"] == {"k": 1}


def test_without_a_session_variable_the_session_stays_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", "s-9")
    policy = tmp_path / "policy.json"
    data = json.loads(files_text())
    data["oddity_session_env"] = ""
    policy.write_text(json.dumps(data), encoding="utf-8")
    line = run_oddity(odd(deployment_file(tmp_path), kind="k", what="w", review_policy=policy))
    assert line["logged"]["session"] == ""


def files_text() -> str:
    from importlib.resources import files

    return files("anamnema").joinpath("config/turn_review.json").read_text(encoding="utf-8")


def test_the_log_is_the_owners_only_and_a_failed_write_is_said(tmp_path: Path) -> None:
    path = deployment_file(tmp_path)
    log = Path(run_oddity(odd(path, kind="k", what="w"))["log"])
    assert oct(log.stat().st_mode & 0o777) == "0o600"
    log.chmod(0o400)
    try:
        with pytest.raises(SetupError, match="the oddity was not logged"):
            run_oddity(odd(path, kind="k", what="w2"))
    finally:
        log.chmod(0o600)


def test_the_question_never_asks_for_an_invented_oddity_or_copied_text() -> None:
    asked = oddities.prompt()
    assert "never invent one" in asked and "never copy a note's text" in asked


def test_a_looser_log_already_there_is_tightened_and_a_symlink_is_refused(tmp_path: Path) -> None:
    path = deployment_file(tmp_path)
    log = tmp_path / "s" / "oddities.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text("", encoding="utf-8")
    log.chmod(0o644)
    run_oddity(odd(path, kind="k", what="w"))
    assert oct(log.stat().st_mode & 0o777) == "0o600"
    target = tmp_path / "elsewhere.jsonl"
    target.write_text("", encoding="utf-8")
    log.unlink()
    log.symlink_to(target)
    with pytest.raises(SetupError, match="the oddity was not logged"):
        run_oddity(odd(path, kind="k", what="w"))
    assert target.read_text(encoding="utf-8") == ""


def test_the_question_reads_as_sentences() -> None:
    asked = oddities.prompt()
    assert "housekeeping). Say what happened" in asked
    assert ".Say" not in asked
