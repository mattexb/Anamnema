"""Lesson merging: the judge's answer checked, batching, the policy file and the command."""

import argparse
import json
from pathlib import Path
from typing import Any

import pytest
from extraction_fixtures import completion
from test_lesson_graph import lessons as lessons
from test_lesson_merge import Encoder, Provider, _merge, _services
from test_lesson_merge import two as two

from anamnema.concepts import load_vocabulary
from anamnema.ingest_config import archive_settings
from anamnema.lesson_merge import Merger, lesson_merge_policy, merge_lessons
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
