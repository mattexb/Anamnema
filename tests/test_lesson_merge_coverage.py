"""Lesson merging: the judge's answer checked, batching, the policy file and the command."""

import argparse
import json
from pathlib import Path
from typing import Any, cast

import pytest
from extraction_fixtures import completion
from test_lesson_graph import lessons as lessons
from test_lesson_merge import Encoder, Provider, _merge, _services
from test_lesson_merge import two as two

from anamnema.concepts import load_vocabulary
from anamnema.ingest_config import archive_settings
from anamnema.lesson_merge import (
    MERGED,
    Merger,
    lesson_merge_policy,
    merge_born,
    merge_lessons,
)
from anamnema.lesson_merge_cli import add_merge_lessons_arguments, run_merge_lessons, source_rows
from anamnema.setup_config import SetupError, load_config


def _group(*lessons: tuple[str, str]) -> list[dict[str, Any]]:
    """Lessons as the store returns them: an id and the one note each rests on."""
    return [
        {
            "lesson_id": lesson,
            "statement": f"Statement of {lesson}.",
            "mechanism": "A guess loses the decision.",
            "routes": [{"condition": "c", "correction": "k", "notes": [note], "exception": False}],
            "concepts": ["own-concept"],
            "severity": "normal",
            "status": "reviewed",
            "episodes": [{"note": note, "evidence": "observed"}],
        }
        for lesson, note in lessons
    ]


def _route(notes: list[str]) -> dict[str, Any]:
    return {"condition": "Before it", "correction": "Read it", "notes": notes, "exception": False}


def test_the_judge_drops_each_merge_that_does_not_hold_and_says_why() -> None:
    groups = [_group(("a", "note-a"), ("b", "note-b")), _group(("c", "note-c"), ("d", "note-d"))]
    answer = {
        "merges": [
            _merge(lessons=["L1", "L3"], routes=[_route(["n1"])]),
            _merge(
                lessons=["L1", "L2"],
                routes=[_route(["n1"])],
                concepts=["source-verification", "own-concept", "invented-concept"],
                discrepancies=[
                    {"note": "n3", "reason": "outside this merge"},
                    {"note": "n2", "reason": "n2 said another value"},
                ],
            ),
            _merge(lessons=["L2", "L1"], routes=[_route(["n1"])]),
            _merge(lessons=["L3", "L4"], routes=[_route(["n3"])], statement="  "),
        ]
    }
    provider = Provider(answer)
    merger = Merger(provider, lesson_merge_policy(), load_vocabulary())
    judged = merger.judge(groups, {}, {})
    assert judged.problems == [
        "merge 1: lessons of different groups",
        "merge 2: unknown concepts dropped",
        "merge 2: a discrepancy names a note outside it",
        "merge 3: a lesson already merged in this answer",
        "merge 4: no statement",
    ]
    assert [merge.lessons for merge in judged.merges] == [("a", "b")]
    kept = judged.merges[0]
    assert kept.concepts == ("own-concept",)
    assert kept.discrepancies == (("note-b", "note-b said another value"),)
    assert "Group 2:" in provider.prompts[0]


def test_an_answer_that_is_not_the_structured_form_is_refused() -> None:
    provider = Provider({"unexpected": True})
    merger = Merger(provider, lesson_merge_policy(), load_vocabulary())
    two_note_group = _group(("a", "note-a"), ("b", "note-b"))
    with pytest.raises(SetupError, match="invalid structured answer"):
        merger.judge([two_note_group], {}, {})


def test_a_policy_file_that_is_missing_or_wrong_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid lesson merge policy \(FileNotFoundError\)"):
        lesson_merge_policy(tmp_path / "absent.json")
    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid lesson merge policy \(ValidationError\)"):
        lesson_merge_policy(wrong)


def test_groups_over_the_batch_size_are_judged_in_separate_calls(two: Any) -> None:
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    small = services.merger.policy.model_copy(update={"batch_notes": 3})
    services.merger.policy = small
    pair = ["lesson-one", "lesson-two"]
    result = merge_lessons(services, owner, given=[pair, pair], write=False)
    assert result["groups_judged"] == 2
    assert len(result["calls"]) == 2
    assert len(provider.prompts) == 2


class Sources:
    """Opens a note's source as the lookup does: rows with cited ones marked, or a refusal."""

    def __init__(self, opened: dict[str, Any] | None) -> None:
        self.opened = opened

    def open_note(self, _store: Any, _instance: str, _note: str) -> dict[str, Any]:
        if self.opened is None:
            raise SetupError("no source for this note")
        return self.opened


def rows_of(count: int) -> list[dict[str, Any]]:
    return [{"speaker": "owner", "text": f"row {n}", "cited": False} for n in range(count)]


def test_the_judge_sees_the_cited_source_rows_first_cut_to_size() -> None:
    rows = [
        {"speaker": "owner", "text": "an uncited   row", "cited": False},
        {"speaker": "agent", "text": "the cited row about thirty days", "cited": True},
        "not a row",
    ]
    shown = source_rows(Sources({"rows": rows}), None, "example", 2, 20)
    assert shown("n1") == ["agent: the cited row", "owner: an uncited ro"]


def test_a_note_without_rows_or_source_shows_none() -> None:
    assert source_rows(Sources({"rows": rows_of(1)}), None, "example", 0, 50)("n1") == []
    assert source_rows(Sources(None), None, "example", 2, 50)("n1") == []
    assert source_rows(Sources({"rows": "none"}), None, "example", 2, 50)("n1") == []


def _args(instance: str, model_file: Path | None, *argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    add_merge_lessons_arguments(parser)
    parser.add_argument("--instance", default=instance)
    extra = [] if model_file is None else ["--lesson-model-file", str(model_file)]
    return parser.parse_args([*extra, *argv])


def test_the_command_needs_the_lesson_model_and_a_sensible_limit(two: Any, tmp_path: Path) -> None:
    owner, graph = two
    config = (load_config(), archive_settings())
    sources = Sources({"rows": rows_of(1)})
    no_model_args = _args(owner, None)
    encoder = Encoder()
    with pytest.raises(SetupError, match="needs --lesson-model-file"):
        run_merge_lessons(no_model_args, config, graph.store, encoder, sources)
    model = tmp_path / "model.gguf"
    zero_limit_args = _args(owner, model, "--limit", "0")
    limit_encoder = Encoder()
    with pytest.raises(SetupError, match="--limit must be at least 1"):
        run_merge_lessons(zero_limit_args, config, graph.store, limit_encoder, sources)


def test_the_command_judges_the_named_group_and_a_dry_run_changes_nothing(
    two: Any, model_service: Any
) -> None:
    owner, graph = two
    setup = load_config()
    setup = setup.model_copy(
        update={
            "services": setup.services.model_copy(
                update={
                    "notes": setup.services.notes.model_copy(update={"port": model_service.port})
                }
            )
        }
    )
    model_service.chat_replies.append(completion(json.dumps({"merges": [_merge()]})))
    args = _args(
        owner,
        model_service.model_file,
        "--group",
        "lesson-one",
        "lesson-two",
        "--dry-run",
        "--limit",
        "1",
    )
    sources = Sources({"rows": rows_of(2)})
    result = run_merge_lessons(args, (setup, archive_settings()), graph.store, Encoder(), sources)
    assert result["instance"] == owner
    assert result["groups_judged"] == 1
    assert result["calls"][0]["merges"][0]["kept"] == "lesson-one"
    assert not result["calls"][0]["written"]
    assert "owner: row 0" in model_service.calls[0]["messages"][0]["content"]
    assert graph.get(owner, "lesson-two")["status"] != "merged"


def test_two_lessons_resting_on_one_note_show_it_once_under_one_label() -> None:
    merger = Merger(Provider({"merges": []}), lesson_merge_policy(), load_vocabulary())
    group = _group(("a", "note-shared"), ("b", "note-shared"))
    prompt, lesson_ids, note_ids = merger.prompt([group], {}, {})
    assert note_ids == {"n1": "note-shared"}
    assert lesson_ids == {"L1": "a", "L2": "b"}
    assert prompt.count("[n1]") == 2


def test_no_close_lessons_means_no_judge_call(lessons: Any) -> None:
    owner, graph = lessons
    services, provider = _services(graph, {"merges": []})
    result = merge_lessons(services, owner)
    assert result == {"groups_found": 0, "groups_judged": 0, "calls": []}
    assert provider.prompts == []


def test_a_merge_without_discrepancies_flags_no_note(two: Any) -> None:
    owner, graph = two
    services, _ = _services(graph, {"merges": [_merge(discrepancies=[])]})
    result = merge_lessons(services, owner)
    assert result["calls"][0]["merges"][0]["kept"] == "lesson-one"
    flagged = graph.store.read(
        f"MATCH (n:{graph.store.settings.note_label} {{instance:$o}})-[e:EPISODE_OF]->"
        f"(:{graph.store.settings.lesson_label}) WHERE e.discrepancy IS NOT NULL RETURN n",
        o=owner,
    )
    assert flagged == []


def _revision(graph: Any, owner: str, identity: str) -> int:
    return int(graph.get(owner, identity, current=False)["revision"])


def _wide(services: Any) -> None:
    services.merger.policy = services.merger.policy.model_copy(update={"similarity": 0.0})


def test_a_lesson_born_with_a_twin_is_judged_beside_it_and_one_without_costs_nothing(
    two: Any,
) -> None:
    # the source project a task: only a lesson just made with a twin at the similarity is judged.
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    _wide(services)
    alone = merge_born(services, owner, {"lesson-nobody": 1})
    assert alone["groups_found"] == 0
    assert alone["skipped"] == ["lesson-nobody"]
    assert provider.prompts == []
    twinned = merge_born(services, owner, {"lesson-two": _revision(graph, owner, "lesson-two")})
    assert twinned["groups_judged"] == 1
    assert len(provider.prompts) == 1
    assert "error" not in twinned
    # What the store holds now, not what was attempted: lesson-two was absorbed.
    assert twinned["stored"]["lesson-two"]["status"] == MERGED
    assert twinned["stored"]["lesson-two"]["merged_into"] == "lesson-one"


def test_a_newborn_revised_since_or_not_reviewed_is_never_merged_at_birth(two: Any) -> None:
    # Elian, 2026-12-04: the newborn's eligibility is rechecked, and a lesson in conflict waits
    # for its review instead of being folded into another.
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    _wide(services)
    now = _revision(graph, owner, "lesson-two")
    stale = merge_born(services, owner, {"lesson-two": now - 1})
    assert stale["skipped"] == ["lesson-two"]
    assert stale["groups_found"] == 0
    settle = graph.store.settings

    def conflict(tx: Any) -> None:
        tx.run(
            f"MATCH (l:{settle.lesson_label} {{instance:$owner, lesson_id:'lesson-one'}}) "
            "SET l.status='conflict'",
            owner=owner,
        ).consume()

    graph.store.write(conflict)
    beside = merge_born(services, owner, {"lesson-two": now})
    assert beside["groups_found"] == 0  # its only twin is in conflict
    assert provider.prompts == []
    assert beside["stored"]["lesson-two"]["status"] != MERGED


def test_a_lesson_revised_between_judgement_and_write_stops_the_merge(
    two: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    _wide(services)
    born = {"lesson-two": _revision(graph, owner, "lesson-two")}
    judge = services.merger.judge

    def judge_then_revise(*args: Any) -> Any:
        found = judge(*args)
        settle = graph.store.settings

        def revise(tx: Any) -> None:
            tx.run(
                f"MATCH (l:{settle.lesson_label} {{instance:$owner, lesson_id:'lesson-one'}}) "
                "SET l.revision = l.revision + 1",
                owner=owner,
            ).consume()

        graph.store.write(revise)
        return found

    monkeypatch.setattr(services.merger, "judge", judge_then_revise)
    before = graph.get(owner, "lesson-one", current=False)
    result = merge_born(services, owner, born)
    assert "changed since it was judged" in result["error"]
    assert result["calls"] == []
    assert result["stored"]["lesson-two"]["status"] != MERGED
    after = graph.get(owner, "lesson-one", current=False)
    assert after["statement"] == before["statement"]
    assert len(provider.prompts) == 1


def test_an_absorb_of_a_changed_or_retired_lesson_is_refused_whole(two: Any) -> None:
    from anamnema.lesson_merge import _absorb_in

    def _absorb(store: Any, *args: Any) -> None:
        store.write(lambda tx: _absorb_in(tx, store.settings, owner, *args[1:]))

    owner, graph = two
    now = _revision(graph, owner, "lesson-two")
    with pytest.raises(SetupError, match="changed before its absorb"):
        _absorb(graph.store, owner, "lesson-one", {"lesson-two": now + 1}, "r", "m")
    assert graph.get(owner, "lesson-two", current=False)["status"] != MERGED
    settle = graph.store.settings

    def retire(tx: Any) -> None:
        tx.run(
            f"MATCH (l:{settle.lesson_label} {{instance:$owner, lesson_id:'lesson-two'}}) "
            "SET l.status='retired'",
            owner=owner,
        ).consume()

    graph.store.write(retire)
    with pytest.raises(SetupError, match="changed before its absorb"):
        _absorb(graph.store, owner, "lesson-one", {"lesson-two": now}, "r", "m")
    assert graph.get(owner, "lesson-two", current=False)["status"] == "retired"


def test_a_birth_merge_that_fails_after_a_merge_reports_what_is_stored(
    two: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Elian, 2026-12-04: after partial progress the result must describe the persisted state.
    from anamnema import lesson_merge

    owner, graph = two
    services, _ = _services(graph, {"merges": [_merge()]})
    _wide(services)
    real = lesson_merge.merge_lessons
    seen: list[Any] = []

    def first_then_fail(*args: Any, **kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs["given"])
        if len(seen) > 1:
            raise SetupError("the lesson model stopped")
        return real(*args, **kwargs)

    monkeypatch.setattr(lesson_merge, "merge_lessons", first_then_fail)
    monkeypatch.setattr(
        lesson_merge,
        "groups_of",
        lambda pairs, limit: [["lesson-one", "lesson-two"], ["lesson-one", "lesson-two"]],
    )
    result = merge_born(services, owner, {"lesson-two": _revision(graph, owner, "lesson-two")})
    assert result["error"] == "the lesson model stopped"
    assert result["groups_judged"] == 1
    assert result["stored"]["lesson-two"]["status"] == MERGED


def test_a_build_merges_the_lessons_it_makes_through_the_lesson_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from anamnema import lesson_cli

    seen: list[tuple[str, dict[str, int]]] = []

    def born(services: Any, instance: str, ids: dict[str, int]) -> dict[str, Any]:
        seen.append((instance, ids))
        services.rows("note-one")
        return {"groups_judged": 0}

    monkeypatch.setattr(lesson_cli, "merge_born", born)
    args = argparse.Namespace(lesson_merge_config=None)
    reach = cast("Any", (None, Encoder(), Sources(None)))
    birth = lesson_cli._birth_merge(args, Provider({}), reach)
    assert birth("owner", {"lesson-new": 1}) == {"groups_judged": 0}
    assert seen == [("owner", {"lesson-new": 1})]


def _raw(graph: Any, owner: str, identity: str) -> dict[str, Any]:
    """Every stored property of a lesson and of its episode links, vector included."""
    s = graph.store.settings
    rows = graph.store.read(
        f"MATCH (l:{s.lesson_label} {{instance:$owner, lesson_id:$id}}) "
        "OPTIONAL MATCH ()-[e:EPISODE_OF]->(l) "
        "WITH l, e ORDER BY e.note "
        "RETURN properties(l) AS lesson, collect(properties(e)) AS episodes",
        owner=owner,
        id=identity,
    )
    return rows[0]


def test_a_merge_that_fails_after_the_kept_write_commits_nothing(
    two: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Elian, 2026-12-04: the kept write, the absorbs and the flags are one transaction.
    from anamnema import lesson_merge

    owner, graph = two
    services, _ = _services(graph, {"merges": [_merge()]})
    kept, other = _raw(graph, owner, "lesson-one"), _raw(graph, owner, "lesson-two")

    def fail(*args: Any) -> None:
        raise SetupError("the absorb failed")

    monkeypatch.setattr(lesson_merge, "_absorb_in", fail)
    with pytest.raises(SetupError, match="the absorb failed"):
        merge_lessons(services, owner, given=[["lesson-one", "lesson-two"]])
    assert _raw(graph, owner, "lesson-one") == kept
    assert _raw(graph, owner, "lesson-two") == other


def test_an_absorbed_lesson_changed_after_the_judge_refuses_the_merge_and_keeps_the_change(
    two: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, graph = two
    services, _ = _services(graph, {"merges": [_merge()]})
    kept = _raw(graph, owner, "lesson-one")
    judge = services.merger.judge
    s = graph.store.settings

    def judge_then_revise(*args: Any) -> Any:
        found = judge(*args)

        def revise(tx: Any) -> None:
            tx.run(
                f"MATCH (l:{s.lesson_label} {{instance:$owner, lesson_id:'lesson-two'}}) "
                "SET l.revision = l.revision + 1, l.statement = 'Changed by another writer.'",
                owner=owner,
            ).consume()

        graph.store.write(revise)
        return found

    monkeypatch.setattr(services.merger, "judge", judge_then_revise)
    with pytest.raises(SetupError, match="lesson-two changed since it was judged"):
        merge_lessons(services, owner, given=[["lesson-one", "lesson-two"]])
    assert _raw(graph, owner, "lesson-one") == kept
    other = _raw(graph, owner, "lesson-two")["lesson"]
    assert other["statement"] == "Changed by another writer."
    assert other.get("status") != MERGED
    assert "merge_lock" not in other
