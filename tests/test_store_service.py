"""``store --apply`` as a client of ``anamnema serve``: one request per closed window, named by
its key and run. The service rebuilds the window from its own archive and its saved chunk
results; the repeat plan is saved before any graph effect, and the notes, their occurrences and
their topic placement commit in one transaction. A crash anywhere in that transaction leaves
nothing of the window, and ``--finish`` ends where one uninterrupted run would."""

import json
import threading
from typing import Any

import pytest
from test_archive_records import client
from test_extraction import memory_workflow as memory_workflow
from test_extraction import workflow as workflow

from anamnema import transcript_client
from anamnema.archive_mongo import MongoArchive
from anamnema.cli import main
from anamnema.graph_store import GraphStore
from anamnema.graph_topics import GraphTopics
from anamnema.memory_client import Write
from anamnema.merge_graph import MergeGraph
from anamnema.setup_config import SetupError

__all__ = ["memory_workflow", "workflow"]


def _processed(workflow: Any, capsys: pytest.CaptureFixture[str]) -> str:
    assert main([*workflow["args"], "--apply"]) == 0
    return str(json.loads(capsys.readouterr().out)["run"])


def _store_args(workflow: Any, run: str, *flags: str) -> list[str]:
    pairs = workflow["options"]
    return [
        "store",
        *pairs,
        "--file",
        str(workflow["source"]),
        "--session",
        "s",
        "--closed",
        "--run",
        run,
        "--journal-dir",
        str(workflow["journal"]),
        "--apply",
        *flags,
    ]


def _state(workflow: Any) -> list[dict[str, Any]]:
    """The window's notes as content, provenance and topic membership."""
    store: GraphStore = workflow["store"]
    s = store.settings
    rows = store.read(
        f"MATCH (n:{s.note_label} {{instance:$owner, session:'s'}}) "
        f"OPTIONAL MATCH (n)-[:IN_GROUP]->(g:{s.group_label}) "
        "WITH n, collect(g.kind) AS groups "
        "RETURN n.text AS text, n.kind AS kind, n.run AS run, n.source_ids AS sources, "
        "coalesce(n.placement_pending, false) AS pending, groups",
        owner=workflow["instance"],
    )
    return sorted(({**row, "groups": sorted(row["groups"])} for row in rows), key=str)


def test_a_window_is_stored_through_the_service_once(
    workflow: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _processed(workflow, capsys)
    assert main(_store_args(workflow, run)) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["status"] == "complete"
    assert [w["inserted"] for w in first["windows"]] == [2]
    state = _state(workflow)
    assert len(state) == 2
    assert all(note["sources"] and not note["pending"] and note["groups"] for note in state)
    assert main(_store_args(workflow, run)) == 0
    again = json.loads(capsys.readouterr().out)
    assert again["windows"][0]["replayed"] is True
    assert _state(workflow) == state


@pytest.mark.parametrize("cut", ["after-put", "after-occurrences", "between-placements"])
def test_a_crash_in_the_window_commit_leaves_nothing_and_finish_ends_as_one_run(
    workflow: Any,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    cut: str,
) -> None:
    run = _processed(workflow, capsys)
    with monkeypatch.context() as patch:
        if cut == "after-put":
            real_put = GraphStore.put

            def put_then_die(self: GraphStore, *args: Any) -> int:
                real_put(self, *args)
                raise SetupError("the service stopped after a note was put")

            patch.setattr(GraphStore, "put", put_then_die)
        elif cut == "after-occurrences":
            real_append = MergeGraph.append

            def append_then_die(self: MergeGraph, *args: Any) -> None:
                real_append(self, *args)
                raise SetupError("the service stopped after the occurrences")

            patch.setattr(MergeGraph, "append", append_then_die)
        else:
            real_place = GraphTopics.place
            placed: list[str] = []

            def place_then_die(self: GraphTopics, instance: str, identity: str) -> Any:
                result = real_place(self, instance, identity)
                placed.append(identity)
                if len(placed) == 1:
                    raise SetupError("the service stopped between two placements")
                return result

            patch.setattr(GraphTopics, "place", place_then_die)
        assert main(_store_args(workflow, run)) == 2
    held = json.loads(capsys.readouterr().out)
    assert held["status"] == "partial" and held["held"][0]["held"] == "accepted"
    assert _state(workflow) == []
    assert main(_store_args(workflow, run, "--finish")) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["status"] == "complete"
    assert [w["inserted"] for w in done["windows"]] == [2]
    state = _state(workflow)
    assert len(state) == 2
    assert all(note["sources"] and not note["pending"] and note["groups"] for note in state)


def test_a_window_without_its_saved_chunks_is_refused_and_nothing_stored(
    workflow: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(_store_args(workflow, "no-such-run")) == 2
    capsys.readouterr()
    assert _state(workflow) == []


def test_a_window_the_archive_does_not_hold_is_refused(
    workflow: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _processed(workflow, capsys)
    remote = client(workflow["options"])
    body = {"substrate": "claude", "session": "s", "window": "0" * 64, "run": run}
    with pytest.raises(SetupError, match="422"):
        remote.write(remote.service.store_window_path, body, Write("unknownwindow"))
    assert _state(workflow) == []


def test_a_local_merge_option_is_refused_and_a_hook_folder_is_read_here(
    workflow: Any, capsys: pytest.CaptureFixture[str], tmp_path: Any
) -> None:
    run = _processed(workflow, capsys)
    assert main(_store_args(workflow, run, "--merge-config", str(tmp_path / "given"))) == 2
    assert "service's own repeat merge" in capsys.readouterr().err
    assert _state(workflow) == []
    # The hooks' folder is read here; only the deliveries inside each window are sent.
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    assert main(_store_args(workflow, run, "--hook-state-dir", str(hooks))) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "complete"


def test_two_stores_at_once_keep_each_note_once(
    workflow: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    run = _processed(workflow, capsys)
    codes: list[int] = []

    def store() -> None:
        codes.append(main(_store_args(workflow, run)))

    threads = [threading.Thread(target=store) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    capsys.readouterr()
    assert sorted(codes) in ([0, 0], [0, 2])
    assert main(_store_args(workflow, run, "--finish")) == 0
    capsys.readouterr()
    assert len(_state(workflow)) == 2


def test_a_held_record_batch_stops_before_any_window_is_sent(
    workflow: Any, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transcript never archived: its record batches are new, the archive refuses them, and
    no window is sent."""
    sent: list[str] = []
    real = transcript_client.send_part

    def watched(remote: Any, route: Any, body: Any, request_id: str, finish: bool) -> Any:
        sent.append(route[0])
        return real(remote, route, body, request_id, finish)

    def refused(*_: Any) -> Any:
        raise SetupError("archive write failed (AutoReconnect); safe to rerun")

    monkeypatch.setattr(transcript_client, "send_part", watched)
    monkeypatch.setattr(MongoArchive, "write", refused)
    assert main(_store_args(workflow, "a-run")) == 2
    held = json.loads(capsys.readouterr().out)
    assert held["status"] == "partial" and held["archive"]["held"]
    assert sent and "/v1/commands/store-window" not in sent
    assert _state(workflow) == []
