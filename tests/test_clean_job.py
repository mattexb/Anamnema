"""``clean --apply`` on the service's merge judge: a client with no model, once per request id,
each judge call's verdicts saved as they come, partial results reported, a crash resumed
without judging a saved part again, and a note edited meanwhile left unmarked."""

import argparse
import threading
from typing import Any

import pytest
from service_fixtures import graph_commands
from test_note_clean import SAME, Judge, _note
from test_note_clean import stored as stored

from anamnema import model_jobs
from anamnema.clean_cli import CleanServices
from anamnema.graph_store import query
from anamnema.memory_client import NotSent
from anamnema.merge_judge import Verdict
from anamnema.merge_policy import merge_policy
from anamnema.model_jobs import CleanApplyCommand, clean_job, model_command
from anamnema.note_clean_graph import clean_policy
from anamnema.receipts import RequestInProgress
from anamnema.remote_cli import run_remote, through_service
from anamnema.retrieval_config import load_retrieval
from anamnema.service_http import Delivery
from anamnema.setup_config import SetupError

__all__ = ["stored"]


def services(judge: Judge, batch: int = 8) -> CleanServices:
    merge = merge_policy().model_copy(update={"enabled": True, "batch_pairs": batch})
    return CleanServices(judge, merge, clean_policy())


def apply(
    graph: Any, instance: str, given: CleanServices, request_id: str, **delivery: bool
) -> dict[str, Any]:
    request = CleanApplyCommand(subject=("note:old", "note:new", "note:twin"))
    per_token = load_retrieval().characters_per_token
    return model_command(
        graph.store,
        instance,
        request,
        Delivery(request_id, delivery.get("resolve", False), delivery.get("finish", False)),
        lambda: clean_job(graph.store, given, instance, request, per_token),
    )


def args(instance: str, **fields: Any) -> argparse.Namespace:
    base = {
        "subject": ["note:old", "note:new"],
        "apply": True,
        "list": False,
        "undo": None,
        "reason": None,
        "merge_model_file": None,
        "request_id": None,
        "finish": False,
    }
    return argparse.Namespace(command="clean", instance=instance, **{**base, **fields})


def twin(graph: Any, instance: str) -> None:
    """A second repeat of ``old``: the pass then judges three pairs, one per part with a batch
    of one."""
    graph.store.put(
        instance,
        (
            _note(
                instance, "twin", "2026-11-22T10:00:00+00:00", SAME, "The rack sits in room four."
            ),
        ),
    )


def test_a_client_with_no_model_applies_a_pass_on_the_service_once(stored: Any) -> None:
    instance, graph = stored
    judge = Judge(Verdict.CLAIM)
    assert through_service(args(instance))
    client = graph_commands(graph.store, instance, clean=services(judge))
    done = run_remote(args(instance), client)
    assert done["applied"] is True and [row["note"] for row in done["merged"]] == ["new"]
    assert graph.store.note(instance, "new")["repeat_of"] == "old"
    assert judge.calls == 1
    request_id = "pass1"
    first = apply(graph, instance, services(judge), request_id)
    assert apply(graph, instance, services(judge), request_id) == {**first, "replayed": True}
    assert apply(graph, instance, services(judge), request_id, resolve=True)["state"] == "stored"
    with pytest.raises(NotSent, match="--merge-model-file cannot travel"):
        through_service(args(instance, merge_model_file="model.gguf"))


def test_a_crash_after_part_one_resumes_without_judging_it_again(
    stored: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, graph = stored
    twin(graph, instance)
    judge = Judge(Verdict.CLAIM)
    given = services(judge, batch=1)
    asked = judge.stored_verdicts

    def dies_on_the_second_call(pairs: Any) -> Any:
        if judge.calls == 1:
            raise KeyboardInterrupt("the service died during the second judge call")
        return asked(pairs)

    with monkeypatch.context() as patch:
        patch.setattr(judge, "stored_verdicts", dies_on_the_second_call)
        with pytest.raises(KeyboardInterrupt):
            apply(graph, instance, given, "pass2")
    looked = apply(graph, instance, given, "pass2", resolve=True)
    assert looked == {"state": "accepted", "parts_saved": 1, "parts": 3, "result": None}
    assert "repeat_of" not in graph.store.note(instance, "new")
    calls = judge.calls
    done = apply(graph, instance, given, "pass2", finish=True)
    assert judge.calls == calls + 2  # only the two unsaved parts are judged
    assert done["parts"] == 3 and done["judged"] == 3
    assert {row["note"] for row in done["merged"]} == {"new", "twin"}


def test_a_failed_judge_call_is_reported_as_not_judged(stored: Any) -> None:
    instance, graph = stored
    twin(graph, instance)
    done = apply(graph, instance, services(Judge(None), batch=1), "pass3")
    assert done["deferred"] == 3 and done["judged"] == 0 and not done["merged"]


def test_a_note_edited_during_the_pass_is_left_unmarked(
    stored: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, graph = stored
    judge = Judge(Verdict.CLAIM)
    asked = judge.stored_verdicts
    label = graph.store.settings.note_label

    def edited_meanwhile(pairs: Any) -> Any:
        found = asked(pairs)
        graph.store.write(
            lambda tx: query(
                tx,
                f"MATCH (n:{label} {{instance:$i, note_id:'new'}}) SET n.text = 'Room five now.'",
                i=instance,
            )
        )
        return found

    monkeypatch.setattr(judge, "stored_verdicts", edited_meanwhile)
    done = apply(graph, instance, services(judge), "pass4")
    assert done["stale"] == 1 and done["judged"] == 0 and not done["merged"]
    assert "repeat_of" not in graph.store.note(instance, "new")


def test_a_service_with_no_merge_model_refuses_the_pass(stored: Any) -> None:
    instance, graph = stored
    client = graph_commands(graph.store, instance)
    with pytest.raises(Exception, match="no model for this build"):
        run_remote(args(instance), client)
    assert "repeat_of" not in graph.store.note(instance, "new")


class Stop(BaseException):
    """The winning finisher stops mid-pass, as a dying process does; no ``except Exception``
    catches it."""


def test_a_fenced_out_finisher_never_overwrites_the_parts_a_later_one_saved(
    stored: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finisher A has judged part 1 and is saving it: at the boundary between its claim check
    and its write, finisher B claims, judges and saves, then stops at part 3. A is fenced out.
    The resume judges only what no one saved."""
    instance, graph = stored
    twin(graph, instance)
    judge = Judge(Verdict.CLAIM)
    given = services(judge, batch=1)
    apply_once = judge.stored_verdicts
    calls: dict[str, int] = {}
    finisher_b: list[threading.Thread] = []

    def counted(pairs: Any) -> Any:
        name = threading.current_thread().name
        calls[name] = calls.get(name, 0) + 1
        if name == "B" and calls[name] == 2:
            raise Stop("B stops before part 3 is saved")
        if name == "A" and calls[name] == 2:
            finisher_b[0].join()  # A drafts its next part only once B is done
        return apply_once(pairs)

    monkeypatch.setattr(judge, "stored_verdicts", counted)
    with pytest.raises(KeyboardInterrupt):  # accepted, nothing saved
        with monkeypatch.context() as patch:
            patch.setattr(
                judge, "stored_verdicts", lambda _: (_ for _ in ()).throw(KeyboardInterrupt())
            )
            apply(graph, instance, given, "race1")
    held = model_jobs._held
    stopped: list[BaseException] = []

    def run_b() -> None:
        try:
            apply(graph, instance, given, "race1", finish=True)
        except BaseException as exc:  # noqa: BLE001 - the thread reports how B ended
            stopped.append(exc)

    def boundary(*given_args: Any) -> None:
        if not finisher_b:
            finisher_b.append(threading.Thread(target=run_b, name="B"))
            finisher_b[0].start()
            finisher_b[0].join(timeout=3)  # B runs here unless the receipt is locked
        held(*given_args)

    monkeypatch.setattr(model_jobs, "_held", boundary)
    a_ended: list[BaseException] = []

    def run_a() -> None:
        try:
            apply(graph, instance, given, "race1", finish=True)
        except BaseException as exc:  # noqa: BLE001
            a_ended.append(exc)

    finisher_a = threading.Thread(target=run_a, name="A")
    finisher_a.start()
    finisher_a.join(timeout=60)
    finisher_b[0].join(timeout=60)
    assert isinstance(a_ended[0], RequestInProgress)
    assert isinstance(stopped[0], Stop)
    monkeypatch.setattr(model_jobs, "_held", held)
    looked = apply(graph, instance, given, "race1", resolve=True)
    assert looked["parts_saved"] == 2  # A's part 1 and B's part 2 both kept
    before = sum(calls.values())
    done = apply(graph, instance, given, "race1", finish=True)
    assert sum(calls.values()) == before + 1  # only part 3 is judged again
    assert done["judged"] == 3


def test_finishing_an_unknown_id_says_so_even_with_no_model(stored: Any) -> None:
    instance, graph = stored
    client = graph_commands(graph.store, instance)  # no merge model on this service
    with pytest.raises(SetupError, match="404.*nothing to finish"):
        run_remote(args(instance, request_id="unknown1", finish=True), client)
