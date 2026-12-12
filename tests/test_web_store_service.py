"""``web-store`` as a client of ``anamnema serve``: each facts file once per id, its notes, their
occurrences, placement and outdating committed in one transaction. A file moves to the stored
folder only on a confirmed stored answer and to the stuck folder only when its input is wrong in
itself; an outage or an unknown outcome leaves it waiting."""

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from service_fixtures import free_port
from test_archive_records import isolated
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow
from test_web_store import POLICY, fact, facts_file

from anamnema import memory_service, settings_files
from anamnema.cli import main
from anamnema.graph_store import GraphStore
from anamnema.graph_topics import GraphTopics
from anamnema.setup_config import SetupError

__all__ = ["memory_workflow"]


@pytest.fixture
def served(memory_workflow: Any, tmp_path: Path) -> tuple[str, GraphStore, list[str]]:
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    options = _cli_options(owner, engine, encoder, archive, tmp_path, typed=True)
    return owner, engine.store, isolated(options, tmp_path)


def _web_store(options: list[str], root: Path, *flags: str) -> list[str]:
    return ["web-store", *options, "--facts-dir", str(root / "facts"), "--limit", "5", *flags]


def _notes(store: GraphStore, owner: str) -> list[dict[str, Any]]:
    s = store.settings
    rows = store.read(
        f"MATCH (n:{s.note_label} {{instance:$owner, kind:'web'}}) "
        f"OPTIONAL MATCH (n)-[:IN_GROUP]->(g:{s.group_label}) "
        "WITH n, collect(g.kind) AS groups "
        "RETURN n.text AS text, n.source_ids AS sources, "
        "coalesce(n.placement_pending, false) AS pending, groups",
        owner=owner,
    )
    return sorted(({**row, "groups": sorted(row["groups"])} for row in rows), key=str)


def _stored(path: Path) -> bool:
    return (path.parent / POLICY.stored_folder / path.name).is_file()


def _stuck(path: Path) -> bool:
    return (path.parent / POLICY.stuck_folder / path.name).is_file()


def test_a_facts_file_is_stored_once_and_moved_only_then(
    served: Any, tmp_path: Path, capsys: Any
) -> None:
    owner, store, options = served
    path = facts_file(tmp_path, "c1", [fact("Kettles boil water at 100 C.", "2026-11")])
    original = path.read_text(encoding="utf-8")
    assert main(_web_store(options, tmp_path)) == 0
    done = json.loads(capsys.readouterr().out)
    assert (done["files"], done["notes"], done["status"]) == (1, 1, "complete")
    assert not path.exists() and _stored(path)
    notes = _notes(store, owner)
    assert len(notes) == 1 and notes[0]["sources"] and not notes[0]["pending"]
    path.write_text(original, encoding="utf-8")
    assert main(_web_store(options, tmp_path)) == 0
    assert json.loads(capsys.readouterr().out)["files"] == 1
    assert _notes(store, owner) == notes


@pytest.mark.parametrize("cut", ["after-put", "between-placements"])
def test_a_crash_in_the_commit_leaves_the_file_waiting_and_finish_ends_as_one_run(
    served: Any, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch, cut: str
) -> None:
    owner, store, options = served
    path = facts_file(
        tmp_path, "c2", [fact("Tea steeps in four minutes."), fact("Snow is cold at noon.")]
    )
    with monkeypatch.context() as patch:
        if cut == "after-put":
            real_put = GraphStore.put

            def put_then_die(self: GraphStore, *args: Any) -> int:
                real_put(self, *args)
                raise SetupError("the service stopped after a note was put")

            patch.setattr(GraphStore, "put", put_then_die)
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
        assert main(_web_store(options, tmp_path)) == 2
    held = json.loads(capsys.readouterr().out)
    assert held["status"] == "partial" and held["held"][0]["held"] == "accepted"
    assert path.exists() and not _stored(path) and not _stuck(path)
    assert _notes(store, owner) == []
    assert main(_web_store(options, tmp_path, "--finish")) == 0
    done = json.loads(capsys.readouterr().out)
    assert (done["files"], done["notes"]) == (1, 2)
    assert _stored(path)
    notes = _notes(store, owner)
    assert len(notes) == 2 and all(n["sources"] and not n["pending"] for n in notes)


def test_only_input_wrong_in_itself_goes_to_stuck(served: Any, tmp_path: Path, capsys: Any) -> None:
    """A file this machine cannot read as facts is set aside unsent; one the service refuses as
    invalid (a search time that is no time) is set aside with the service's reason."""
    owner, store, options = served
    unreadable = facts_file(tmp_path, "c3", [fact("A fact.")])
    unreadable.write_text("{not json", encoding="utf-8")
    refused = facts_file(tmp_path, "c4", [fact("Another fact.")])
    kept = json.loads(refused.read_text(encoding="utf-8"))
    refused.write_text(json.dumps({**kept, "at": "no time at all"}), encoding="utf-8")
    assert main(_web_store(options, tmp_path)) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["refused"] == 2 and done["files"] == 0
    assert _stuck(unreadable) and _stuck(refused)
    reason = (refused.parent / POLICY.stuck_folder / "c4.error").read_text(encoding="utf-8")
    assert "422" in reason
    assert _notes(store, owner) == []


def test_an_outage_leaves_the_file_waiting_not_stuck(
    served: Any, tmp_path: Path, capsys: Any
) -> None:
    owner, store, options = served
    at = options.index("--service-config") + 1
    service = json.loads(Path(options[at]).read_text(encoding="utf-8"))
    service["bind"]["port"] = free_port()
    away = tmp_path / "service-away.json"
    away.write_text(json.dumps(service), encoding="utf-8")
    elsewhere = [*options[:at], str(away), *options[at + 1 :]]
    path = facts_file(tmp_path, "c5", [fact("Rain falls down.")])
    assert main(_web_store(elsewhere, tmp_path)) == 2
    capsys.readouterr()
    assert path.exists() and not _stuck(path) and not _stored(path)
    assert main(_web_store(options, tmp_path)) == 0
    capsys.readouterr()
    assert _stored(path) and len(_notes(store, owner)) == 1


def test_two_runs_at_once_store_each_note_once(served: Any, tmp_path: Path, capsys: Any) -> None:
    owner, store, options = served
    path = facts_file(tmp_path, "c6", [fact("Bread rises in a warm room.")])
    original = path.read_text(encoding="utf-8")
    copy = tmp_path / "copy"
    twin = facts_file(copy, "c6", [fact("Bread rises in a warm room.")])
    twin.write_text(original, encoding="utf-8")
    codes: list[int] = []

    def run(root: Path) -> None:
        codes.append(main(_web_store(options, root)))

    threads = [threading.Thread(target=run, args=(root,)) for root in (tmp_path, copy)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    capsys.readouterr()
    assert sorted(codes) in ([0, 0], [0, 2])
    for root in (tmp_path, copy):
        assert main(_web_store(options, root, "--finish")) == 0
        capsys.readouterr()
    assert _stored(path) and _stored(twin)
    assert len(_notes(store, owner)) == 1


@pytest.mark.parametrize("answer", [{}, {"notes": "three"}], ids=["empty", "malformed"])
def test_a_success_that_is_not_a_stored_result_leaves_the_file_waiting(
    served: Any, tmp_path: Path, capsys: Any, monkeypatch: pytest.MonkeyPatch, answer: Any
) -> None:
    """A service whose web-store answers a 2xx with no stored result: through the command
    line the file stays waiting and the run is partial. (A stored lookup with such a result is
    held the same way: ``test_an_empty_or_malformed_success_is_never_taken_as_stored``.)"""
    owner, store, options = served
    path = facts_file(tmp_path, "c7", [fact("Ice melts above zero.")])
    monkeypatch.setattr(memory_service, "web_store_command", lambda *_: dict(answer))
    assert main(_web_store(options, tmp_path)) == 2
    held = json.loads(capsys.readouterr().out)
    assert held["status"] == "partial" and held["held"][0]["held"] == "unknown"
    assert path.exists() and not _stored(path) and not _stuck(path)
    assert held["files"] == 0


def test_the_service_stores_web_facts_on_the_web_store_rule_it_was_started_with(
    memory_workflow: Any, tmp_path: Path, capsys: Any
) -> None:
    """serve --web-store-config: a recheck rule other than the packaged one dates the note; the
    client's facts folders stay its own."""
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    rule = POLICY.model_copy(update={"recheck_days": 3})
    assert rule.recheck_days != POLICY.recheck_days
    packaged = json.loads(settings_files.text("web.json"))
    config = tmp_path / "web.json"
    config.write_text(
        json.dumps({**packaged, "store": rule.model_dump(mode="json")}), encoding="utf-8"
    )
    serve = ("--web-store-config", str(config))
    options = _cli_options(owner, engine, encoder, archive, tmp_path, typed=True, serve_args=serve)
    path = facts_file(tmp_path, "c8", [fact("Paint dries in a day.")])
    assert main(_web_store(isolated(options, tmp_path), tmp_path)) == 0
    capsys.readouterr()
    assert _stored(path)
    (row,) = engine.store.read(
        f"MATCH (n:{engine.store.settings.note_label} {{instance:$owner, kind:'web'}}) "
        "RETURN n.web_recheck_after AS recheck",
        owner=owner,
    )
    assert row["recheck"] == "2026-12-02"
