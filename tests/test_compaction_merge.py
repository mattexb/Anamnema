"""A compaction's rebuild by groups (the source project rebuild groups, origins and keeps_focus)."""

from typing import Any

from anamnema.briefing_change import Change, rebuild_policy
from anamnema.briefing_select import brief_selector
from anamnema.compaction_merge import (
    Member,
    Plan,
    groups_of,
    keeps_focus,
    plan_of,
    rebuild_groups,
)
from anamnema.subjects import Resolved

DUE = Change("9 added", 9, 10)
QUIET = Change("", 0, 10)
BEHIND = Change("1 added", 1, 100)


def _member(name: str, parent: str = "", subject: str | None = None) -> Member:
    subject = subject or f"subject {name}"
    origins = ({"subject": subject, "selectors": [f"note:{name}-first"]},)
    return Member(name, subject, parent, origins, {})


def _ready(briefing: str, cited: list[str]) -> dict[str, Any]:
    return {
        "exit": 0,
        "summary": {"briefing": briefing, "status": "ready", "metadata": {"cited": cited}},
    }


class Builds:
    """Records each build and answers from a queue of results."""

    def __init__(self, *results: dict[str, Any]) -> None:
        self.results, self.calls = list(results), list[tuple[str, list[str], str, list[Any]]]()

    def __call__(self, subject: str, keys: list[str], parent: str, origins: list[Any]) -> Any:
        self.calls.append((subject, keys, parent, origins))
        return self.results.pop(0)


def test_a_briefing_travels_with_the_held_ones_under_it() -> None:
    members = {
        "b1": _member("b1"),
        "b2": _member("b2", "b1"),
        "b3": _member("b3", "b2"),
        "b4": _member("b4", "not-held"),
    }
    assert groups_of(members) == [["b1", "b2", "b3"], ["b4"]]


def test_each_first_subject_is_looked_up_again_and_its_close_notes_kept() -> None:
    def resolver(subject: str) -> Resolved:
        assert subject == "subject b1"
        return Resolved([brief_selector("note:fresh"), brief_selector("note:b1-first")], ["c1"], [])

    plan = plan_of(_member("b1"), resolver)
    assert plan.keys == ["note:b1-first", "note:fresh"]
    assert plan.close == ["c1"]
    assert plan_of(_member("b1"), None) == Plan(["note:b1-first"], [])


def test_a_group_that_did_not_move_is_not_rebuilt() -> None:
    members = {"b1": _member("b1"), "b2": _member("b2", "b1")}
    plans = {name: Plan([f"note:{name}"], []) for name in members}
    builds = Builds()
    outcome = rebuild_groups(members, plans, {"b1": QUIET, "b2": BEHIND}, builds, rebuild_policy())
    assert builds.calls == []
    assert outcome["unchanged"] == ["b1"]
    assert outcome["behind"] == {"b2": "1 added"}
    assert outcome["merged"] == {}


def test_a_top_with_narrower_ones_becomes_one_page_keeping_each_focus() -> None:
    members = {"b1": _member("b1"), "b2": _member("b2", "b1")}
    plans = {"b1": Plan(["note:x", "note:y"], ["c1"]), "b2": Plan(["note:y"], ["c2"])}
    builds = Builds(_ready("merged", ["c1", "c2"]))
    outcome = rebuild_groups(members, plans, {"b1": DUE, "b2": QUIET}, builds, rebuild_policy())
    subject, keys, parent, origins = builds.calls[0]
    assert "1. subject b1\n2. subject b2" in subject
    assert "as its own focus" in subject
    assert keys == ["note:x", "note:y"]
    assert parent == ""
    assert [o["subject"] for o in origins] == ["subject b1", "subject b2"]
    assert outcome["merged"] == {"b1": "merged", "b2": "merged"}
    assert outcome["replaced"] == {}


def test_a_merge_that_loses_a_focus_falls_back_to_each_member_alone() -> None:
    members = {"b1": _member("b1"), "b2": _member("b2", "b1")}
    plans = {"b1": Plan(["note:x"], ["c1"]), "b2": Plan(["note:y"], ["c2"])}
    builds = Builds(_ready("merged", ["c1"]), _ready("n1", []), _ready("n2", []))
    outcome = rebuild_groups(members, plans, {"b1": DUE, "b2": DUE}, builds, rebuild_policy())
    assert [call[0] for call in builds.calls[1:]] == ["subject b1", "subject b2"]
    assert builds.calls[2][2] == "b1"  # a narrower one keeps the briefing it narrows
    assert outcome["merged"] == {}
    assert outcome["replaced"] == {"b1": "n1", "b2": "n2"}


def test_a_failed_build_keeps_the_old_briefing() -> None:
    members = {"b1": _member("b1")}
    builds = Builds({"exit": 2, "summary": None})
    outcome = rebuild_groups(
        members, {"b1": Plan(["note:x"], [])}, {"b1": DUE}, builds, rebuild_policy()
    )
    assert outcome["replaced"] == {}
    assert outcome["stages"][0]["stage"] == "briefing:b1"


def test_without_a_lookup_a_merge_must_still_cite_each_member_page() -> None:
    """With the encoder down the close notes are each member's own page-1 citations, so a merge
    that buries the narrower subject is refused and each member is rebuilt alone."""
    top = Member("b1", "subject b1", "", ({"subject": "subject b1", "selectors": []},), {})
    narrow = Member(
        "b2", "subject b2", "b1", ({"subject": "subject b2", "selectors": []},), {"cited": ["c2"]}
    )
    members = {"b1": top, "b2": narrow}
    plans = {name: plan_of(member, None) for name, member in members.items()}
    assert plans["b2"].close == ["c2"]
    assert plans["b1"].close == []
    builds = Builds(_ready("merged", ["c1"]), _ready("n1", []), _ready("n2", []))
    outcome = rebuild_groups(members, plans, {"b1": DUE, "b2": DUE}, builds, rebuild_policy())
    assert outcome["merged"] == {}
    assert outcome["replaced"] == {"b1": "n1", "b2": "n2"}


def test_a_member_keeps_its_focus_with_no_close_note_to_cite() -> None:
    assert keeps_focus([], [])
    assert keeps_focus(["a"], ["a", "b"])
    assert not keeps_focus(["a"], ["b"])
