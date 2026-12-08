"""Lessons in conflict at the turn end: held back, asked once."""

import io
import json
from pathlib import Path
from typing import Any

from anamnema import recall_hook, turn_review
from anamnema.hook_session import SessionState, save_session, state_path
from anamnema.lesson_review import lesson_review
from anamnema.recall_hook import RecallDeployment

CONFLICT = {
    "id": "lesson-chain",
    "statement": "Never chain shell commands.",
    "conflict": "n4 (2026-11-30) allows chaining; n1 forbids it",
}


def test_lessons_in_conflict_come_once_with_the_commands_that_settle_them(tmp_path: Path) -> None:
    found: list[dict[str, Any]] = [CONFLICT]
    pointer = lesson_review(lambda: found, "aurum", tmp_path)
    assert pointer is not None and "1 lesson(s) in conflict are held back" in pointer
    page = (tmp_path / "aurum.lesson-conflicts.md").read_text(encoding="utf-8")
    assert "## lesson-chain" in page and "allows chaining" in page
    assert "retire-lesson" in page and "settle-lesson" in page
    assert lesson_review(lambda: found, "aurum", tmp_path) is None
    found.append({"id": "lesson-other", "statement": "s"})
    assert lesson_review(lambda: found, "aurum", tmp_path) is not None
    assert "what disagrees: not stated" in (tmp_path / "aurum.lesson-conflicts.md").read_text(
        encoding="utf-8"
    )


def test_none_or_an_unreadable_list_brings_nothing(tmp_path: Path) -> None:
    def broken() -> list[dict[str, Any]]:
        raise ConnectionError("service down")

    assert lesson_review(list, "aurum", tmp_path) is None
    assert lesson_review(broken, "aurum", tmp_path) is None


def test_a_review_stop_brings_the_lessons_in_conflict(tmp_path: Path, monkeypatch: Any) -> None:
    def bearer(_deployment: Any, _service: Any) -> str:
        return "fixture-bearer"

    monkeypatch.setattr(recall_hook, "service_bearer", bearer)

    def ask(url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        if url.endswith("/v1/lessons/conflicts"):
            assert body == {"limit": policy.concept_review_limit}
            return {"conflicts": [CONFLICT]}
        if url.endswith("/v1/entities/questions"):
            return {"ambiguous": [], "unconfirmed": [], "moves": []}
        if url.endswith("/v1/concepts"):
            return {"concepts": []}
        return {"notes": [], "absent": list(body.get("notes") or [])}

    deployment = RecallDeployment(
        instance="aurum", cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
    )
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(path, SessionState())
    policy = turn_review.turn_review_policy().model_copy(update={"review_every_turns": 1})
    stop = io.StringIO(json.dumps({"session_id": "s1", "cwd": str(tmp_path)}))
    out = turn_review.run_review(stop, deployment, None, policy, ask)
    assert out["decision"] == "block"
    assert "1 lesson(s) in conflict are held back" in out["reason"]
