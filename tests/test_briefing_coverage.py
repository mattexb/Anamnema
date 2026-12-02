"""Briefing requests, rebuild from a held bundle, replacement records and delivery refusals."""

import argparse
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from test_briefing_stack import bundle
from test_briefing_stack import stack as stack
from test_continuity import continuity as continuity
from test_graph import note

from anamnema.briefing_change import Change, rebuild_policy
from anamnema.briefing_cli import add_brief_arguments, brief_request, run_brief
from anamnema.briefing_delivery_cli import add_briefing_delivery, run_briefing_delivery
from anamnema.briefing_files import BriefFiles, brief_file_policy
from anamnema.briefing_inputs import prepare_briefing
from anamnema.briefing_policy import briefing_policy
from anamnema.briefing_refresh import (
    FILES,
    REPLACEMENTS,
    RefreshDeployment,
    held_briefings,
    load_replacements,
    record_replacements,
    record_session_replacements,
    refresh_session,
)
from anamnema.briefing_render import RenderedBrief
from anamnema.briefing_stack import stack_policy
from anamnema.compaction_merge import Member, Plan, change_of, member_of, rebuild_groups
from anamnema.setup_config import SetupError
from anamnema.speech_policy import speech_policy

NOTHING: Any = None


def _files(tmp_path: Path) -> BriefFiles:
    return BriefFiles(tmp_path / "bundles", brief_file_policy())


def _saved(files: BriefFiles, metadata: dict[str, Any]) -> str:
    page = RenderedBrief(("# Page\n",), (1,), (), "# Review\n")
    return files.save("example", page, metadata)


def _args(tmp_path: Path, *argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_brief_arguments(parser)
    parser.add_argument("--instance", default="example")
    parser.add_argument("--speech-config", type=Path)
    return parser.parse_args(["--briefing-root", str(tmp_path / "bundles"), *argv])


def test_several_small_notes_share_one_batch_with_their_own_labels() -> None:
    notes = [
        {"id": name, "text": "A fixture observation.", "kind": "fact", "said_at": "2026-01-01"}
        for name in ("first", "second", "third")
    ]
    inputs = prepare_briefing(notes, {}, briefing_policy(), speech_policy())
    assert len(inputs.batches) == 1
    assert inputs.batches[0].labels == {"n1": "first", "n2": "second", "n3": "third"}
    assert inputs.batches[0].text.count("A fixture observation.") == 3


def test_a_rebuild_asks_again_for_the_subject_and_selectors_the_bundle_recorded(
    tmp_path: Path,
) -> None:
    files = _files(tmp_path)
    identity = _saved(files, {"subject": "retention", "selectors": ["note:n1", "group:g1"]})
    request = brief_request(_args(tmp_path, "--rebuild", identity))
    assert request.subject == "retention"
    assert [selector.key for selector in request.selectors] == ["note:n1", "group:g1"]


@pytest.mark.parametrize(
    ("metadata", "message"),
    [
        ({"subject": "retention"}, "no valid selector provenance"),
        ({"subject": "retention", "selectors": ["note:n1", 7]}, "no valid selector provenance"),
        ({"subject": "retention", "selectors": ["free text"]}, "selector must be"),
        ({"selectors": ["note:n1"]}, "cannot be read or validated"),
        ({"subject": "retention", "selectors": []}, "needs a subject and selectors"),
    ],
)
def test_a_held_bundle_that_cannot_be_asked_again_is_refused(
    tmp_path: Path, metadata: dict[str, Any], message: str
) -> None:
    identity = _saved(_files(tmp_path), metadata)
    rebuild_args = _args(tmp_path, "--rebuild", identity)
    with pytest.raises(SetupError, match=message):
        brief_request(rebuild_args)


def test_a_request_file_needs_a_real_subject_and_at_least_one_selector(tmp_path: Path) -> None:
    request = tmp_path / "request.json"
    request.write_text(
        '{"subject": "   ", "selectors": [{"kind": "note", "value": "n1"}]}', encoding="utf-8"
    )
    empty_subject_args = _args(tmp_path, "--request", str(request))
    with pytest.raises(SetupError, match="needs a subject and selectors"):
        brief_request(empty_subject_args)
    request.write_text('{"subject": "retention", "selectors": []}', encoding="utf-8")
    empty_selectors_args = _args(tmp_path, "--request", str(request))
    with pytest.raises(SetupError, match="needs a subject and selectors"):
        brief_request(empty_selectors_args)
    absent_request_args = _args(tmp_path, "--request", str(tmp_path / "absent.json"))
    with pytest.raises(SetupError, match="cannot be read or validated"):
        brief_request(absent_request_args)


def test_a_brief_needs_a_judge_configuration_that_can_be_read(tmp_path: Path) -> None:
    request = tmp_path / "request.json"
    request.write_text(
        '{"subject": "retention", "selectors": [{"kind": "note", "value": "n1"}]}',
        encoding="utf-8",
    )
    no_judge_args = _args(tmp_path, "--request", str(request))
    with pytest.raises(SetupError, match="requires --judge-config"):
        run_brief(no_judge_args, NOTHING, NOTHING)
    broken = tmp_path / "judge.json"
    broken.write_text("{}", encoding="utf-8")
    args = _args(tmp_path, "--request", str(request), "--judge-config", str(broken))
    with pytest.raises(SetupError, match="native judge configuration cannot be read"):
        run_brief(args, NOTHING, NOTHING)


def test_a_held_bundle_gives_its_subject_parent_and_first_asks(tmp_path: Path) -> None:
    files = _files(tmp_path)
    plain = _saved(files, {"subject": "retention", "selectors": ["note:n1"]})
    member = member_of(files, "example", plain)
    assert (member.subject, member.parent) == ("retention", "")
    assert member.origins == ({"subject": "retention", "selectors": ["note:n1"]},)
    narrowed = _saved(
        files,
        {
            "subject": "retention days",
            "selectors": ["note:n1", "note:n2"],
            "parent": plain,
            "origins": [
                {"subject": "retention", "selectors": ["note:n1"]},
                {"subject": 5, "selectors": []},
                "not an origin",
            ],
        },
    )
    child = member_of(files, "example", narrowed)
    assert child.parent == plain
    assert child.origins == ({"subject": "retention", "selectors": ["note:n1"]},)
    for metadata in ({"selectors": ["note:n1"]}, {"subject": "retention", "selectors": "note:n1"}):
        broken = _saved(files, metadata)
        with pytest.raises(SetupError, match="no subject or selectors to rebuild from"):
            member_of(files, "example", broken)


def test_how_far_a_subject_moved_is_read_from_the_notes_it_holds_now(graph: Any) -> None:
    owner = "briefing-" + "coverage"
    graph.put(owner, (note(owner, "note-one"),))
    metadata = {"started": "2020-01-01T00:00:00+00:00", "selected": []}
    member = Member("b1", "retention", "", (), metadata)
    moved = change_of(graph, owner, member, Plan(["note:note-one"], []))
    assert moved == Change("1 added", 1, 0)
    empty = change_of(graph, owner, member, Plan([], []))
    assert empty.unknown
    assert "does not say" in empty.reason


def test_a_build_that_is_not_ready_replaces_nothing() -> None:
    member = Member("b1", "retention", "", ({"subject": "retention", "selectors": []},), {})
    due = Change("9 added", 9, 10)
    unfinished = {"exit": 0, "summary": {"status": "partial", "briefing": None, "metadata": {}}}
    calls: list[str] = []

    def build(subject: str, keys: list[str], parent: str, origins: list[Any]) -> dict[str, Any]:
        calls.append(subject)
        return unfinished

    outcome = rebuild_groups(
        {"b1": member}, {"b1": Plan(["note:n1"], [])}, {"b1": due}, build, rebuild_policy()
    )
    assert calls == ["retention"]
    assert outcome["replaced"] == {}
    assert outcome["merged"] == {}


def _deployment(stack: Any, tmp_path: Path, instance: str = "example") -> RefreshDeployment:
    config = tmp_path / "continuity.json"
    config.write_text(stack.continuity.config.model_dump_json(), encoding="utf-8")
    return RefreshDeployment(
        instance=instance,
        briefing_root=stack.bundles.root,
        stack_root=stack.root,
        state_directory=tmp_path / "nightly",
        continuity_config=config,
    )


def test_a_refresh_deployment_names_absolute_paths(stack: Any, tmp_path: Path) -> None:
    relative_root = Path("bundles")
    with pytest.raises(ValidationError, match="must be absolute"):
        RefreshDeployment(
            instance="example",
            briefing_root=relative_root,
            stack_root=tmp_path / "stack",
            state_directory=tmp_path / "nightly",
            continuity_config=tmp_path / "continuity.json",
        )


def test_a_damaged_or_oversized_replacement_record_is_never_used(tmp_path: Path) -> None:
    folder = tmp_path / "nightly"
    folder.mkdir(mode=0o700)
    FILES.save(folder / REPLACEMENTS, b"{broken")
    with pytest.raises(SetupError, match="replacement record is invalid"):
        load_replacements(folder, "example", 4096)
    FILES.save(folder / REPLACEMENTS, b'{"instance": "example"}')
    size = (folder / REPLACEMENTS).stat().st_size
    with pytest.raises(SetupError, match="exceeds configured bound"):
        record_replacements(folder, "example", {"old": "new"}, size + 8)
    with pytest.raises(SetupError, match="exceeds configured bound"):
        record_session_replacements(folder, "example", "session-one", {"old": "new"}, size + 8)
    assert load_replacements(folder, "example", 4096).replaced == {}


def test_held_briefings_skips_a_missing_stack_and_a_damaged_state(
    stack: Any, tmp_path: Path
) -> None:
    assert held_briefings(tmp_path / "no-stack", "example") == []
    identity = bundle(stack)
    stack.deliver("session-one", identity)
    damaged = stack.root / "damaged-session"
    damaged.mkdir(mode=0o700)
    FILES.save(damaged / stack_policy().state_file, b"{broken")
    assert held_briefings(stack.root, "example") == [identity]
    assert held_briefings(stack.root, "another-assistant") == []


def test_a_replacement_for_another_assistant_is_not_delivered(stack: Any, tmp_path: Path) -> None:
    deployment = _deployment(stack, tmp_path, instance="other")
    deployment.state_directory.mkdir(mode=0o700)
    record_replacements(deployment.state_directory, "other", {"old": "new"}, 4096)
    with pytest.raises(SetupError, match="differs from the continuity deployment"):
        refresh_session(deployment, "session-one")


def _delivery(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_briefing_delivery(parser)
    return parser.parse_args(list(argv))


def test_a_page_outside_the_bundle_is_not_read(stack: Any, tmp_path: Path) -> None:
    identity = bundle(stack)
    base = ["read", "--instance", "example", "--briefing-root", str(stack.bundles.root)]
    answer = run_briefing_delivery(_delivery(*base, "--briefing", identity))
    assert answer["page"] == 1
    assert answer["required_read_registered"] is False
    for page in ("0", "2"):
        args = _delivery(*base, "--briefing", identity, "--page", page)
        with pytest.raises(SetupError, match="outside the committed bundle"):
            run_briefing_delivery(args)


def test_a_session_of_another_assistant_cannot_be_acted_on(stack: Any, tmp_path: Path) -> None:
    config = tmp_path / "continuity.json"
    config.write_text(stack.continuity.config.model_dump_json(), encoding="utf-8")
    args = _delivery(
        "status",
        "--instance",
        "another-assistant",
        "--briefing-root",
        str(stack.bundles.root),
        "--continuity-config",
        str(config),
        "--stack-root",
        str(stack.root),
        "--session",
        "session-one",
    )
    with pytest.raises(SetupError, match="differs from the continuity deployment"):
        run_briefing_delivery(args)
