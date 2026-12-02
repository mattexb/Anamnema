"""The to-check list as the assistant sees it: the batch page, open doubts and doubtful lines."""

from pathlib import Path

from anamnema import check_queue as checkqueue
from anamnema.check_queue import CHECKED, DEFERRED, Entry


def _entry(note: str, reason: str, state: str = checkqueue.PENDING, **fields: str) -> Entry:
    return Entry(note, reason, checkqueue.SOURCE_FLAG, state=state, **fields)


def test_a_batch_page_names_each_suspect_and_how_many_wait_for_the_next() -> None:
    shown = [
        _entry("n1", "two values", subject="Retention", queued_at="2026-11-02T05:00:00+00:00"),
        _entry("n2", "stale", queued_at="2026-11-02T06:00:00+00:00"),
    ]
    page = checkqueue.batch_page(shown, 3, "anamnema check --file <json>")
    text = "\n".join(page)
    assert "## n1 (subject Retention)" in page
    assert "## n2" in page
    assert "- why suspect: two values" in page
    assert "- from: flag, queued 2026-11-02T05:00" in page
    assert "- anamnema check --file <json>" in page
    assert page[-1] == "3 more wait for the next batch."
    assert "more wait" not in "\n".join(checkqueue.batch_page(shown, 0, "usage"))
    assert text.index("## n1") < text.index("## n2")


def test_only_notes_not_yet_checked_are_in_doubt_and_the_first_reason_stays(
    tmp_path: Path,
) -> None:
    path = tmp_path / "queue.json"
    checkqueue.save(
        path,
        [
            _entry("n1", "first reason"),
            _entry("n1", "second reason", checkqueue.CLAIMED),
            _entry("n2", "was settled", CHECKED),
            _entry("n3", "source unreadable", DEFERRED),
        ],
    )
    assert checkqueue.doubts(path) == {"n1": "first reason", "n3": "source unreadable"}
    assert checkqueue.doubts(tmp_path / "missing.json") == {}


def test_a_delivered_line_says_it_is_in_doubt_and_cuts_a_long_reason() -> None:
    line = checkqueue.in_doubt("- The retention is seven days.", "two   values\nfor one thing")
    assert line == (
        "- IN DOUBT, not checked yet (two values for one thing): The retention is seven days."
    )
    plain = checkqueue.in_doubt("The retention is seven days.", "stale")
    assert plain == "IN DOUBT, not checked yet (stale): The retention is seven days."
    long = checkqueue.in_doubt("- A note.", "w" * 300)
    reason = long.split("(", 1)[1].split("):", 1)[0]
    assert len(reason) == checkqueue.DOUBT_CHARACTERS
    assert reason.endswith("…")


def test_an_entry_is_written_to_the_command_line_as_its_own_fields() -> None:
    entry = _entry("n1", "two values", subject="Retention", session="s1")
    assert checkqueue.entry_dict(entry) == {
        "note": "n1",
        "reason": "two values",
        "source": "flag",
        "subject": "Retention",
        "session": "s1",
        "state": "pending",
        "queued_at": "",
        "updated_at": "",
        "defer_reason": "",
    }
