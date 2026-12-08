"""Subject log: empty asks, tails, damaged log lines and a stack that cannot be fully read."""

import json
from pathlib import Path
from typing import Any

import pytest

from anamnema.archive_models import digest
from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_render import RenderedBrief
from anamnema.briefing_stack import HeldBrief, StackState, stack_policy
from anamnema.setup_config import SetupError
from anamnema.subject_log import (
    EXPOSURE,
    REQUEST,
    Held,
    continuation,
    counts,
    covered_by,
    held_in,
    log,
    on_page,
    subject_policy,
)


def held(**changes: Any) -> Held:
    values: dict[str, Any] = {
        "name": "b1",
        "question": "retention",
        "status": "ready",
        "cited": ("n1", "n2"),
        "judged": ("n3",),
        "pages": (("n4",),),
        "unread": (),
        "selected": ("n1", "n2", "n3", "n4"),
        "parent": "",
    }
    return Held(**{**values, **changes})


@pytest.mark.parametrize("content", [None, b"\xff\xfe", b'{"unknown": 1}'])
def test_a_subject_policy_that_cannot_be_read_is_refused(tmp_path: Path, content) -> None:
    path = tmp_path / "subject.json"
    if content is not None:
        path.write_bytes(content)
    with pytest.raises(SetupError, match="invalid subject policy"):
        subject_policy(path)


def test_no_notes_are_covered_and_no_page_is_owed() -> None:
    assert covered_by([held()], []) is None
    assert on_page([held()], []) is None


def test_only_a_ready_briefing_with_further_pages_can_hold_the_notes() -> None:
    assert on_page([held(status="partial")], ["n4"]) is None
    assert on_page([held(pages=())], ["n1"]) is None
    assert on_page([held()], ["n1", "n2"]) is None
    two = held(name="b2", cited=("n1",), judged=(), pages=(("n5",), ("n6",)))
    assert on_page([held(pages=()), two], ["n1", "n6"]) == (two, 3)
    assert on_page([held(), two], ["n1", "n5"]) == (two, 2)


def test_a_tail_is_offered_again_only_for_the_subject_it_belongs_to() -> None:
    tailed = held(tail=("n7", "n8"))
    assert continuation([held()], ["n1"]) is None
    assert continuation([held(status="partial", tail=("n7",))], ["n1"]) is None
    assert continuation([tailed], ["n9"], "other words") is None
    assert continuation([tailed], ["n1"], "unrelated question") == (tailed, ["n7", "n8"])
    assert continuation([tailed], ["n1"], "  retention ") == (tailed, ["n7", "n8"])
    taken = held(name="b2", parent="b1", selectors=("note:n7", "note:n8", "group:g"))
    assert continuation([tailed, taken], ["n1", "n2"]) is None
    partial = held(name="b3", parent="b1", selectors=("note:n7",))
    assert continuation([tailed, partial], ["n1", "n2"]) == (tailed, ["n8"])


def test_the_count_ignores_a_missing_log_and_damaged_lines(tmp_path: Path) -> None:
    assert counts(tmp_path / "absent.subjects.jsonl")["exposures"] == 0
    path = tmp_path / "s1.subjects.jsonl"
    log(path, EXPOSURE, 1)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{broken\n")
        handle.write(json.dumps(["not", "a", "row"]) + "\n")
    log(path, REQUEST, 1, subject="a", under="")
    found = counts(path)
    assert found["exposures"] == 1
    assert found["requests"] == 1
    assert found["no_request_exposures"] == 0
    assert found["requests_without_exposure"] == 0


@pytest.fixture
def stack(tmp_path: Path):
    files = BriefFiles(tmp_path / "briefings", brief_file_policy())
    policy = stack_policy()

    def bundle(name: str, **metadata: object) -> str:
        pages = RenderedBrief(("# Page one\n",), (5,), (), "# Review\n")
        return files.save("owner", pages, {"subject": name, "status": "ready", **metadata})

    def hold(session: str, entries: dict[str, HeldBrief]) -> None:
        state = StackState(instance="owner", session=session, held=entries)
        folder = tmp_path / "stack" / digest(["owner", session])
        folder.mkdir(parents=True)
        written = folder / policy.state_file
        written.write_text(state.model_dump_json(), encoding="utf-8")
        written.chmod(0o600)  # as the stack writes it

    def read(session: str) -> list[Held]:
        return held_in(tmp_path / "stack", policy, files, "owner", session)

    return bundle, hold, read


def test_a_session_without_a_readable_stack_holds_nothing(stack, tmp_path: Path) -> None:
    _, hold, read = stack
    assert read("never-held") == []
    folder = tmp_path / "stack" / digest(["owner", "garbled"])
    folder.mkdir(parents=True)
    written = folder / stack_policy().state_file
    written.write_text("{not a stack", encoding="utf-8")
    written.chmod(0o600)  # as the stack writes it
    assert read("garbled") == []
    assert hold


def test_a_dropped_repeated_later_page_or_unreadable_bundle_is_left_out(stack) -> None:
    bundle, hold, read = stack
    first = bundle("first", cited=["n1"], pages=[["n2"]])
    second = bundle("second", tail=["n9"])
    hold(
        "s1",
        {
            "a": HeldBrief(briefing=first, page=1, content_bytes=5),
            "again": HeldBrief(briefing=first, page=1, content_bytes=5),
            "later": HeldBrief(briefing=second, page=2, content_bytes=5),
            "dropped": HeldBrief(briefing=second, page=1, content_bytes=5, dropped=True),
            "vanished": HeldBrief(briefing="no-such-bundle", page=1, content_bytes=5),
        },
    )
    found = read("s1")
    assert [entry.name for entry in found] == [first]
    assert found[0].cited == ("n1",)
    assert found[0].pages == (("n2",),)
