"""Source display: citation counts beyond the scan bound, no neighbours, an exactly spent budget."""

from test_source_display import context_archive as context_archive

from anamnema.source_display import SourceDisplay, nearby
from anamnema.window_store import WindowStore


def bounded(context_archive, **policy):
    archive, window, lookup, display, note = context_archive
    narrowed = SourceDisplay(
        WindowStore(archive, display.policy.model_copy(update=policy)), display.reader
    )
    return narrowed, window, lookup, note


def test_more_citations_than_the_scan_bound_leave_the_context_unavailable(context_archive):
    display, window, lookup, note = bounded(context_archive, context_records=1)
    cited = (window.records[8], window.records[9])
    result = display.read(window.boundary.instance, note, cited, lookup.records)
    assert result["rows"] == []
    assert result["context"]["status"] == "unavailable"
    assert "exceeds the configured context scan bound" in result["context"]["reason"]


def test_a_note_without_a_window_shows_no_more_citations_than_the_scan_bound(context_archive):
    display, window, _, _ = bounded(context_archive, context_records=1)
    both = display.cited_only((window.records[8], window.records[9]))
    assert both["rows"] == []
    assert both["context"]["status"] == "unavailable"
    one = display.cited_only((window.records[8],))
    assert [row["text"] for row in one["rows"]] == [
        "Agent cited response with the actual decision."
    ]


def test_with_no_room_for_neighbours_only_the_citations_are_scanned():
    assert nearby(10, [3, 7], 0) == [3, 7]
    assert nearby(10, [3], 3) == [2, 3, 4]


def test_a_budget_spent_exactly_by_the_citation_clips_the_next_row_away(context_archive):
    cited = "Agent cited response with the actual decision."
    display, window, lookup, note = bounded(
        context_archive, source_tokens=len(cited), characters_per_token=1
    )
    result = display.read(window.boundary.instance, note, (window.records[8],), lookup.records)
    assert [row["text"] for row in result["rows"]] == [cited]
    assert result["rows"][0]["clipped"] is False
    assert result["context"]["budget_reached"] is True
    assert result["context"]["status"] == "partial"
