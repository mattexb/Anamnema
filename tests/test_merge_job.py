"""``merge-lessons`` on the service's lesson merge model: a dry run writes nothing, an apply runs
once per request id, a crash after a call is saved is finished without the model, and a merge
whose lessons or notes changed since the judge saw them is never written."""

import argparse
from typing import Any

import pytest
from test_lesson_graph import lessons as lessons
from test_lesson_merge import _merge, _services
from test_lesson_merge import two as two
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema import model_jobs
from anamnema.archive_models import digest
from anamnema.cli import main
from anamnema.graph_store import MemoryConflict, StoreUnavailable, query
from anamnema.lesson_graph import LessonGraph
from anamnema.lesson_merge import MERGED, merge_lessons
from anamnema.memory_client import NotSent
from anamnema.model_jobs import MergeLessonsCommand, merge_job, merge_lessons_command, model_command
from anamnema.remote_cli import through_service
from anamnema.service_http import Delivery
from anamnema.setup_config import SetupError

__all__ = ["lessons", "memory_workflow", "two"]

GROUP = [["lesson-one", "lesson-two"]]


class Sources:
    """No source can be opened: the judge sees no rows."""

    def open_note(self, *_: Any) -> Any:
        raise SetupError("no source in this test")


def apply(services: Any, owner: str, request_id: str, **how: bool) -> Any:
    request = MergeLessonsCommand(groups=(tuple(GROUP[0]),), apply=True)
    delivery = Delivery(request_id, how.get("resolve", False), how.get("finish", False))
    return model_command(
        services.store, owner, request, delivery, lambda: merge_job(services, owner, GROUP, None)
    )


def edit_note(graph: Any, owner: str) -> None:
    graph.store.write(
        lambda tx: query(
            tx,
            f"MATCH (n:{graph.store.settings.note_label} {{instance:$o, note_id:'note-two'}}) "
            "SET n.text = 'Retention is ninety days.'",
            o=owner,
        )
    )


def edited_during(provider: Any, graph: Any, owner: str) -> None:
    answer = provider.generate

    def generate(body: Any) -> str:
        found = answer(body)
        edit_note(graph, owner)  # the note changes while the judge answers
        return found

    provider.generate = generate


def test_a_local_lesson_model_is_refused() -> None:
    base = {"limit": None, "group": [], "dry_run": False, "request_id": None}
    asked = argparse.Namespace(
        command="merge-lessons", instance="o", lesson_model_file=None, **base
    )
    assert through_service(asked)
    asked.lesson_model_file = "m.gguf"
    with pytest.raises(NotSent, match="--lesson-model-file cannot travel"):
        through_service(asked)


def test_a_dry_run_on_the_service_writes_nothing_at_all(
    two: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})

    def no_write(*_: Any) -> Any:
        raise AssertionError("a dry run wrote to the graph")

    monkeypatch.setattr(graph.store, "write", no_write)
    reach = (graph.store, services.encoder, Sources())
    request = MergeLessonsCommand(groups=(tuple(GROUP[0]),))
    done = merge_lessons_command(
        reach, services.merger, owner, request, Delivery("dry", False, False)
    )
    assert done["calls"][0]["merges"][0]["kept"] == "lesson-one" and len(provider.prompts) == 1


def test_an_apply_runs_once_on_the_service_model(two: Any) -> None:
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    first = apply(services, owner, "merge1")
    assert first["status"] == "complete" and first["calls"][0]["merges"][0]["kept"] == "lesson-one"
    assert graph.get(owner, "lesson-two", current=False)["status"] == MERGED
    prompts = len(provider.prompts)
    assert apply(services, owner, "merge1") == {**first, "replayed": True}
    assert len(provider.prompts) == prompts


def test_a_crash_after_the_call_is_saved_finishes_without_the_model(
    two: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("the service died after saving the call")

        patch.setattr(model_jobs, "write_prepared", dies)
        with pytest.raises(RuntimeError):
            apply(services, owner, "merge2")
    looked = apply(services, owner, "merge2", resolve=True)
    assert looked == {"state": "accepted", "parts_saved": 1, "parts": 1, "result": None}
    prompts = len(provider.prompts)
    done = apply(services, owner, "merge2", finish=True)
    assert len(provider.prompts) == prompts and done["status"] == "complete"
    assert graph.get(owner, "lesson-two", current=False)["status"] == MERGED


def test_a_note_edited_during_the_judge_call_refuses_the_merge(two: Any) -> None:
    owner, graph = two
    before = graph.get(owner, "lesson-one")["revision"]
    services, provider = _services(graph, {"merges": [_merge()]})
    edited_during(provider, graph, owner)
    done = apply(services, owner, "merge3")
    assert done["status"] == "partial" and done["stale"] == ["lesson-one", "lesson-two"]
    assert done["calls"][0]["merges"] == []
    assert graph.get(owner, "lesson-one")["revision"] == before
    assert graph.get(owner, "lesson-two", current=False)["status"] != MERGED


def test_the_direct_pass_refuses_a_note_edited_during_the_judge_call(two: Any) -> None:
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    edited_during(provider, graph, owner)
    with pytest.raises(MemoryConflict, match="changed during generation"):
        merge_lessons(services, owner, given=GROUP)
    assert graph.get(owner, "lesson-two", current=False)["status"] != MERGED


def test_a_lesson_revised_after_the_request_is_left_out_of_its_draft(
    two: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("accepted, then the service died before the model ran")

        patch.setattr(model_jobs, "judge_merges", dies)
        with pytest.raises(RuntimeError):
            apply(services, owner, "merge4")
    graph.store.write(
        lambda tx: query(
            tx,
            f"MATCH (l:{graph.store.settings.lesson_label} {{id:$id}}) "
            "SET l.revision = l.revision + 1",
            id=digest([owner, "lesson-two"]),
        )
    )
    done = apply(services, owner, "merge4", finish=True)
    assert done["status"] == "partial"
    assert done["changed_since_asked"] == ["lesson-one", "lesson-two"]
    assert provider.prompts == []


def test_merge_lessons_reaches_the_service_through_the_command_line(
    memory_workflow: Any, tmp_path: Any, capsys: Any
) -> None:
    """``merge-lessons`` with no lesson model file goes through ``anamnema serve``: a service
    without the merge model refuses both modes, and nothing is judged here."""
    instance, _original, engine, server, _, _, _, archive = memory_workflow
    options = _cli_options(instance, engine, server, archive, tmp_path, typed=True)
    assert main(["merge-lessons", "--dry-run", *options]) == 2
    assert "no model" in capsys.readouterr().err
    assert main(["merge-lessons", *options]) == 2
    assert "no model" in capsys.readouterr().err


class Outage:
    """``LessonGraph.get`` failing as an unreachable store, once armed, until it is cleared."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.armed, self.failed = False, 0
        real = LessonGraph.get

        def get(graph: Any, *given: Any, **how: Any) -> Any:
            if self.armed:
                self.failed += 1
                raise StoreUnavailable("the store did not answer")
            return real(graph, *given, **how)

        monkeypatch.setattr(LessonGraph, "get", get)


def arm_after(monkeypatch: pytest.MonkeyPatch, outage: Outage, name: str) -> None:
    """Arm the outage right after ``model_jobs.<name>`` returns."""
    real = getattr(model_jobs, name)

    def armed(*given: Any, **how: Any) -> Any:
        found = real(*given, **how)
        outage.armed = True
        return found

    monkeypatch.setattr(model_jobs, name, armed)


@pytest.mark.parametrize(
    ("after", "saved"), [("merge_plan", 0), ("judge_merges", 1)], ids=["draft", "commit"]
)
def test_a_store_outage_leaves_the_request_resumable_and_finish_merges_once(
    two: Any, monkeypatch: pytest.MonkeyPatch, after: str, saved: int
) -> None:
    """The store fails right after the pin (so at the draft's lesson reads) or right after the
    judge (so at the commit's): nothing is settled as changed or stale, the lookup still says
    accepted, and finish after recovery merges once, reusing a saved call."""
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    outage = Outage(monkeypatch)
    with monkeypatch.context() as patch:
        arm_after(patch, outage, after)
        with pytest.raises(StoreUnavailable):
            apply(services, owner, "merge5")
    assert outage.failed
    outage.armed = False
    looked = apply(services, owner, "merge5", resolve=True)
    assert looked == {"state": "accepted", "parts_saved": saved, "parts": 1, "result": None}
    prompts = len(provider.prompts)
    done = apply(services, owner, "merge5", finish=True)
    assert done["status"] == "complete" and done["groups_judged"] == 1
    assert len(provider.prompts) == prompts + (1 - saved)  # a saved call is not judged again
    assert graph.get(owner, "lesson-two", current=False)["status"] == MERGED
    assert apply(services, owner, "merge5")["replayed"]


def test_groups_judged_counts_only_the_groups_sent_to_the_judge(
    two: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, graph = two
    services, _ = _services(graph, {"merges": [_merge()]})
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("accepted, then the service died before the model ran")

        patch.setattr(model_jobs, "judge_merges", dies)
        with pytest.raises(RuntimeError):
            apply(services, owner, "merge6")
    graph.store.write(
        lambda tx: query(
            tx,
            f"MATCH (l:{graph.store.settings.lesson_label} {{id:$id}}) "
            "SET l.revision = l.revision + 1",
            id=digest([owner, "lesson-two"]),
        )
    )
    done = apply(services, owner, "merge6", finish=True)
    assert done["groups_judged"] == 0


@pytest.mark.parametrize(
    "change", ["SET l.status = 'retired'", "DETACH DELETE l"], ids=["retired", "gone"]
)
def test_a_lesson_retired_or_gone_after_the_request_is_left_out_of_its_draft(
    two: Any, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    owner, graph = two
    services, provider = _services(graph, {"merges": [_merge()]})
    with monkeypatch.context() as patch:

        def dies(*_: Any) -> Any:
            raise RuntimeError("accepted, then the service died before the model ran")

        patch.setattr(model_jobs, "judge_merges", dies)
        with pytest.raises(RuntimeError):
            apply(services, owner, "merge9")
    graph.store.write(
        lambda tx: query(
            tx,
            f"MATCH (l:{graph.store.settings.lesson_label} {{id:$id}}) {change}",
            id=digest([owner, "lesson-two"]),
        )
    )
    done = apply(services, owner, "merge9", finish=True)
    assert done["changed_since_asked"] == ["lesson-one", "lesson-two"]
    assert provider.prompts == []
