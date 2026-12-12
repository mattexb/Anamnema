"""Graph commands through the service: fit, project, rating, clean, audit parts, pictures.

Each write here is guarded where it is made, so the same request sent twice changes nothing the
second time; these tests send it twice and read the store between.
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from neo4j import ManagedTransaction
from service_fixtures import free_port, graph_commands, remote, serve_app, service_settings
from test_graph import note
from test_images import PNG
from test_images import pictures as pictures
from test_typed_writes import Gateway

from anamnema import receipts
from anamnema.graph_commands import (
    AuditCommand,
    CleanCommand,
    ImageCommand,
    ProjectCommand,
    project_command,
)
from anamnema.graph_store import GraphStore, MemoryDenied, StoreUnavailable
from anamnema.graph_topics import GraphTopics
from anamnema.memory_audit import MemoryAudit
from anamnema.memory_client import (
    MemoryClient,
    NotSent,
    ServiceFailed,
    Unresolved,
    Write,
    new_request_id,
)
from anamnema.note_clean_graph import CleanGraph
from anamnema.remote_cli import RemoteLoop, _parts, run_remote, through_service
from anamnema.service_http import Delivery, JsonService
from anamnema.setup_config import SetupError

PROJECT = "fixture-project"


def args(command: str, owner: str, **fields: Any) -> argparse.Namespace:
    return argparse.Namespace(command=command, instance=owner, **fields)


@pytest.fixture
def placed(graph: GraphStore) -> tuple[str, str]:
    """One owner's decision note, stored and placed in its topic group."""
    owner = f"owner-{uuid.uuid4().hex}"
    graph.put(owner, (note(owner),))
    GraphTopics(graph).place(owner, "note-one")
    return owner, GraphTopics.group_id(owner, "note-one")


def fit(owner: str, group: str, check: str, **changes: Any) -> argparse.Namespace:
    fields = {
        "note": "note-one",
        "subject": f"group:{group}",
        "reason": "not about this topic",
        "check_id": check,
        "by": None,
        "restore": False,
    }
    return args("fit", owner, **{**fields, **changes})


def history(graph: GraphStore, owner: str) -> tuple[Any, Any]:
    rows = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{instance:$owner}})-[r:IN_GROUP]->"
        f"(g:{graph.settings.group_label} {{kind:'topic'}}) "
        "RETURN r.fit AS fit, r.fit_history AS history",
        owner=owner,
    )
    return rows[0]["fit"], rows[0]["history"]


def test_a_fit_verdict_sent_again_by_its_check_id_changes_nothing(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, group = placed
    first = remote(graph, fit(owner, group, "fit-1"))
    assert (first["judged"], first["repeated"]) == (1, 0)
    again = remote(graph, fit(owner, group, "fit-1"))
    assert (again["judged"], again["repeated"]) == (1, 1)
    assert history(graph, owner) == ("incorrect", [])
    restored = remote(graph, fit(owner, group, "fit-2", restore=True))
    assert restored["repeated"] == 0
    assert history(graph, owner) == ("restored", ["incorrect fit-1"])
    with pytest.raises(SetupError, match=r"HTTP 422.*has no link"):
        remote(graph, fit(owner, "no-such-group", "fit-3"))


def test_a_project_is_planned_retired_once_and_restored(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, _ = placed
    asked = {"retire": PROJECT, "restore": None, "reason": "the project ended"}
    plan = remote(graph, args("project", owner, **asked, apply=False))
    assert (plan["retiring"], plan["retired"], plan["applied"]) == (1, 0, False)
    assert remote(graph, args("project", owner, **asked, apply=True))["retired"] == 1
    assert remote(graph, args("project", owner, **asked, apply=True))["retired"] == 0
    assert graph.note(owner, "note-one")["status"] == "retired"
    back = {"retire": None, "restore": PROJECT, "reason": None, "apply": True}
    assert remote(graph, args("project", owner, **back))["restored"] == 1
    assert graph.note(owner, "note-one")["status"] == "active"
    with pytest.raises(SetupError, match="HTTP 422.*needs --reason"):
        remote(graph, args("project", owner, **{**asked, "reason": None}, apply=True))


def test_a_rating_is_computed_with_the_service_settings(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, _ = placed
    rated = remote(graph, args("rating", owner, note="note-one", history=False))
    assert rated["note"] == "note-one" and rated["about_now"] is True
    assert {"trust", "effective_trust", "priority", "usefulness"} <= set(rated)
    with pytest.raises(SetupError, match=r"ServiceFailed|HTTP 403|absent"):
        remote(graph, args("rating", owner, note="no-such-note", history=False))


def test_clean_plans_lists_and_refuses_an_undo_of_no_mark(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, _ = placed
    fields = {"subject": [], "list": False, "undo": None, "reason": None, "apply": False}
    plan = remote(graph, args("clean", owner, **fields))
    assert plan["applied"] is False and "Nothing was changed" in plan["line"]
    assert remote(graph, args("clean", owner, **{**fields, "list": True})) == {
        "marked": 0,
        "repeats": [],
    }
    undo = {**fields, "undo": "note-one", "reason": "the source shows it is new"}
    with pytest.raises(SetupError, match="HTTP 422.*not marked as a repeat"):
        remote(graph, args("clean", owner, **undo))
    assert CleanCommand.model_validate_json('{"subject": ["group:x"]}').subject == ("group:x",)


def test_audit_rows_go_in_parts_within_the_request_bound() -> None:
    rows = [{"id": f"n{index}", "drop": True, "reason": "r" * 40} for index in range(40)]
    parts = _parts(rows, 2000)
    assert len(parts) > 1
    assert [row for part in parts for row in part] == rows
    with pytest.raises(NotSent, match="over the request bound"):
        _parts([{"id": "n", "drop": True, "reason": "r" * 4000}], 2000)
    assert _parts([], 2000) == []


def test_an_audit_row_that_makes_no_correction_is_refused_on_the_service(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, _ = placed
    client = graph_commands(graph, owner)
    body = AuditCommand(batch="b1", part=1, rows=[{"id": "note-one"}]).model_dump(mode="json")
    with pytest.raises(SetupError, match="HTTP 422.*no correction"):
        client.write(client.service.audit_command_path, body, Write("batch1p1"))
    assert graph.note(owner, "note-one")["status"] == "active"


def test_every_picture_action_goes_to_the_service_and_a_local_model_is_refused() -> None:
    image = {"command": "image", "out": None}
    for action in ("list", "add", "replace", "keep", "pending", "drop"):
        assert through_service(argparse.Namespace(**image, action=action))
    assert through_service(argparse.Namespace(**{**image, "out": "x.png"}, action="show"))
    for action in ("rekind", "discard"):
        assert through_service(argparse.Namespace(**image, action=action))
    clean = {"command": "clean", "apply": True}
    with pytest.raises(NotSent, match="--merge-model-file cannot travel"):
        through_service(argparse.Namespace(**clean, merge_model_file="model.gguf"))
    assert through_service(argparse.Namespace(**clean, merge_model_file=None))
    assert through_service(argparse.Namespace(command="clean", apply=False))
    with pytest.raises(NotSent, match="does not go through the memory service"):
        run_remote(argparse.Namespace(command="serve", instance="x"))


def test_a_picture_action_on_a_service_without_a_picture_folder_is_refused(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, _ = placed
    fields = {name: None for name in ImageCommand.model_fields if name != "action"}
    with pytest.raises(SetupError, match="HTTP 422.*keeps no pictures"):
        remote(graph, args("image", owner, action="list", out=None, **fields))


def test_a_graph_command_on_a_service_without_the_capability_sends_nothing(
    graph: GraphStore,
) -> None:
    instance = f"e{uuid.uuid4().hex}"
    port = free_port()
    serve_app(JsonService(service_settings(instance, port), {instance: "token-e"}, "old").app, port)
    client = MemoryClient(service_settings(instance, port), "token-e")
    with pytest.raises(NotSent, match="does not offer 'graph-commands'"):
        run_remote(args("rating", instance, note="n", history=False), client)
    with pytest.raises(MemoryDenied):
        graph.note(instance, "n")


def test_the_service_refuses_what_a_client_would_refuse_first(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, _ = placed
    client = graph_commands(graph, owner)
    service = client.service
    refused = [
        (service.project_command_path, {"retire": "a", "restore": "b"}, "schema"),
        (service.lesson_write_command_path, {"operation": "rules", "lesson": "l"}, "rules list"),
        (service.identity_command_path, {"action": "add", "entity": "x"}, "--entity and --text"),
        (service.identity_command_path, {"action": "drop", "entry": "x"}, "--id and --reason"),
        (service.clean_command_path, {"undo": "note-one"}, "needs --reason"),
        (service.loop_command_path, {"read": "checks"}, "start and end"),
    ]
    for path, body, why in refused:
        with pytest.raises(SetupError, match=f"HTTP 422.*{why}"):
            client.write(path, body, Write(None))


def test_a_marked_repeat_is_cleared_once_through_the_service(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, _ = placed
    graph.put(owner, (note(owner, "note-two"),))
    marks = CleanGraph(graph, owner)
    row = {"id": "note-two", "of": "note-one", "verdict": "same", "score": 0.9, "model": "m"}
    assert marks.mark_repeats([row]) == 1
    fields = {"subject": [], "list": False, "apply": False}
    undo = {**fields, "undo": "note-two", "reason": "the source shows it is new"}
    done = remote(graph, args("clean", owner, **undo))
    assert done == {"note": "note-two", "was_repeat_of": "note-one", "undone": True}
    with pytest.raises(SetupError, match="not marked as a repeat"):
        remote(graph, args("clean", owner, **undo))


def test_the_loop_check_reads_notes_through_the_service(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, _ = placed
    client = graph_commands(graph, owner)
    loop = RemoteLoop(client, client.service)
    assert loop.notes([]) == {}
    assert set(loop.notes(["note-one", "absent"])) == {"note-one"}


def test_picture_records_change_through_the_service(pictures: Any) -> None:
    owner, records = pictures
    kept = records.add(owner, PNG, "screenshot", "the rack", "added by hand")
    client = graph_commands(records.store, owner, records.encoder, records)
    fields = {name: None for name in ImageCommand.model_fields if name != "action"}
    base = {**fields, "out": None, "id": kept["id"]}
    shown = run_remote(args("image", owner, action="show", **base), client)
    assert shown["id"] == kept["id"]
    described = run_remote(
        args("image", owner, action="describe", **{**base, "description": "the rack, front"}),
        client,
    )
    assert described["description"] == "the rack, front"
    listed = run_remote(args("image", owner, action="list", **base), client)
    assert [image["id"] for image in listed["images"]] == [kept["id"]]


def test_the_same_id_after_a_change_in_between_makes_no_new_effect(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    """A retire sent again under its id, after a restore in between, answers what it did and
    retires nothing: the receipt, not the current state, says which request changed it."""
    owner, _ = placed
    retire = ProjectCommand(retire=PROJECT, reason="the project ended", apply=True)
    first = project_command(graph, owner, retire, Delivery("retire1", False))
    assert first["retired"] == 1
    restore = ProjectCommand(restore=PROJECT, apply=True)
    assert project_command(graph, owner, restore, Delivery("restore1", False))["restored"] == 1
    again = project_command(graph, owner, retire, Delivery("retire1", False))
    assert again == {**first, "replayed": True}
    assert graph.note(owner, "note-one")["status"] == "active"
    assert project_command(graph, owner, retire, Delivery("retire1", True)) == first
    other = ProjectCommand(retire=PROJECT, reason="another reason", apply=True)
    with pytest.raises(SetupError, match="different operation or payload"):
        project_command(graph, owner, other, Delivery("retire1", False))


def test_a_lost_reply_is_looked_up_by_its_id_and_never_applied_twice(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, group = placed
    direct = graph_commands(graph, owner)
    gateway = Gateway({"home": direct.service.bind.port}, "home")
    try:
        client = MemoryClient(service_settings(owner, gateway.port), direct.bearer)
        request = new_request_id()
        body = {
            "note": "note-one",
            "subject": f"group:{group}",
            "reason": "not about this topic",
            "check_id": "fit-1",
            "by": None,
            "restore": False,
        }
        gateway.lose = True
        with pytest.raises(Unresolved, match=f"--request-id {request}"):
            client.write(client.service.fit_command_path, body, Write(request))
        gateway.lose = False
        restore = fit(owner, group, "fit-2", restore=True, request_id=None)
        run_remote(restore, client)
        looked = run_remote(fit(owner, group, "fit-1", request_id=request), client)
        assert looked["fit"] == "incorrect"
        assert history(graph, owner) == ("restored", ["incorrect fit-1"])
    finally:
        gateway.close()


def drops(graph: GraphStore, owner: str, count: int) -> list[dict[str, Any]]:
    """``count`` stored notes and one audit drop row for each, long enough to need parts."""
    graph.put(owner, tuple(note(owner, f"drop-{index}") for index in range(count)))
    reason = "the source shows this note repeats an older one; " * 60
    return [{"id": f"drop-{index}", "drop": True, "reason": reason} for index in range(count)]


def cut_short(
    graph: GraphStore, owner: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, Path, dict[str, Any], str]:
    """An audit batch of 50 drops in 3 parts whose second part fails: the client, the file, the
    command's fields and the batch's request id."""
    rows = drops(graph, owner, 50)
    path = tmp_path / "corrections.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    client = graph_commands(graph, owner)
    assert len(_parts(rows, client.service.max_request_bytes)) == 3
    base = {"batch": "b1", "file": path, "undo": False, "apply": True, "finish": False}
    calls: list[int] = []
    apply = MemoryAudit.apply

    def second_fails(self: MemoryAudit, *given: Any) -> dict[str, int]:
        calls.append(1)
        if len(calls) == 2:
            raise StoreUnavailable("graph write failed (ServiceUnavailable); safe to resume")
        return apply(self, *given)

    with monkeypatch.context() as patch:
        patch.setattr(MemoryAudit, "apply", second_fails)
        with pytest.raises(Unresolved, match=r"parts 1 of 3 applied; part 2") as cut:
            run_remote(args("audit", owner, **base, request_id=None), client)
    return client, path, base, str(cut.value).split("request ")[1].split(":")[0]


def dropped(graph: GraphStore, owner: str) -> int:
    return sum(graph.note(owner, f"drop-{i}")["status"] == "dropped" for i in range(50))


def test_an_audit_cut_short_after_part_one_is_finished_without_applying_it_twice(
    graph: GraphStore, placed: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _ = placed
    client, _, base, request = cut_short(graph, owner, tmp_path, monkeypatch)
    looked = run_remote(args("audit", owner, **base, request_id=request), client)
    states = [part["state"] for part in looked["parts"]]
    assert states == ["applied", "no receipt yet", "no receipt yet"]
    assert looked["applied"] is False and looked["file_matches_manifest"] is True
    finish = {**base, "finish": True}
    finished = run_remote(args("audit", owner, **finish, request_id=request), client)
    assert [part["state"] for part in finished["parts"]] == ["applied"] * 3
    assert finished["written"]["dropped"] == 50 and finished["applied"] is True
    assert dropped(graph, owner) == 50


def test_an_audit_finish_refuses_a_changed_tail_or_a_truncated_file(
    graph: GraphStore, placed: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _ = placed
    client, path, base, request = cut_short(graph, owner, tmp_path, monkeypatch)
    before = dropped(graph, owner)
    lines = path.read_text(encoding="utf-8").splitlines()
    changed = [*lines[:-1], lines[-1].replace("repeats an older one", "is outdated")]
    finish = {**base, "finish": True}
    for text in ("\n".join(changed), "\n".join(lines[:10])):
        path.write_text(text, encoding="utf-8")
        looked = run_remote(args("audit", owner, **base, request_id=request), client)
        assert looked["file_matches_manifest"] is False and looked["applied"] is False
        with pytest.raises(NotSent, match="no longer matches the manifest"):
            run_remote(args("audit", owner, **finish, request_id=request), client)
    assert dropped(graph, owner) == before


def test_an_audit_part_off_its_manifest_or_an_unknown_batch_applies_nothing(
    graph: GraphStore, placed: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _ = placed
    client, path, base, request = cut_short(graph, owner, tmp_path, monkeypatch)
    before = dropped(graph, owner)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    other = _parts(rows, client.service.max_request_bytes)[0]
    body = {"batch": "b1", "part": 2, "rows": other}
    with pytest.raises(SetupError, match="HTTP 409"):
        client.write(client.service.audit_command_path, body, Write(f"{request}p2"))
    with pytest.raises(SetupError, match="HTTP 422.*kept manifest"):
        client.write(client.service.audit_command_path, body, Write("unknownp2"))
    unknown = new_request_id()
    with pytest.raises(ServiceFailed, match="404"):
        run_remote(args("audit", owner, **base, request_id=unknown), client)
    with pytest.raises(ServiceFailed, match="404"):
        run_remote(args("audit", owner, **{**base, "finish": True}, request_id=unknown), client)
    assert dropped(graph, owner) == before


def test_a_crash_between_a_graph_command_and_its_receipt_leaves_neither(
    graph: GraphStore, placed: tuple[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _ = placed

    def crash(*_: object) -> None:
        raise RuntimeError("the process died after the effect, before the receipt")

    monkeypatch.setattr(receipts, "record", crash)
    retire = ProjectCommand(retire=PROJECT, reason="the project ended", apply=True)
    with pytest.raises(RuntimeError):
        project_command(graph, owner, retire, Delivery("retire1", False))
    assert graph.note(owner, "note-one")["status"] == "active"
    with pytest.raises(SetupError, match="no record of this request id"):
        project_command(graph, owner, retire, Delivery("retire1", True))


def test_a_bound_store_is_not_bound_again_and_changes_no_schema(graph: GraphStore) -> None:
    def nested(tx: ManagedTransaction) -> None:
        bound = graph.bound(tx)
        with pytest.raises(SetupError, match="not bound again"):
            bound.bound(tx)
        with pytest.raises(SetupError, match="schema change"):
            bound.ensure_schema()

    graph.write(nested)


def test_an_occupied_part_id_is_a_conflict_never_an_applied_part(
    graph: GraphStore, placed: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another write already kept under a derived part id, and an id that is no manifest, are
    conflicts: the lookup says so, the finish sends nothing, and nothing more is applied."""
    owner, group = placed
    client, _, base, request = cut_short(graph, owner, tmp_path, monkeypatch)
    before = dropped(graph, owner)
    verdict = {
        "note": "note-one",
        "subject": f"group:{group}",
        "reason": "not about this topic",
        "check_id": "fit-x",
        "by": None,
        "restore": False,
    }
    client.write(client.service.fit_command_path, verdict, Write(f"{request}p2"))
    # The same operation, not this manifest's part: an undo of another batch under part 3's id.
    undo = {"batch": "other", "undo": True}
    client.write(client.service.audit_command_path, undo, Write(f"{request}p3"))
    looked = run_remote(args("audit", owner, **base, request_id=request), client)
    assert [part["state"] for part in looked["parts"]] == ["applied", "conflict", "conflict"]
    assert looked["applied"] is False
    with pytest.raises(NotSent, match="parts 2, 3 hold receipts"):
        run_remote(args("audit", owner, **{**base, "finish": True}, request_id=request), client)
    other = new_request_id()
    client.write(client.service.fit_command_path, {**verdict, "check_id": "fit-y"}, Write(other))
    with pytest.raises(SetupError, match="HTTP 409"):
        run_remote(args("audit", owner, **base, request_id=other), client)
    rows = [json.loads(line) for line in base["file"].read_text(encoding="utf-8").splitlines()]
    first = _parts(rows, client.service.max_request_bytes)[0]
    body = {"batch": "b1", "part": 1, "rows": first}
    with pytest.raises(SetupError, match="HTTP 409"):
        client.write(client.service.audit_command_path, body, Write(f"{other}p1"))
    assert dropped(graph, owner) == before


def test_a_lookup_needs_no_file_and_a_finish_without_it_sends_nothing(
    graph: GraphStore, placed: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _ = placed
    client, path, base, request = cut_short(graph, owner, tmp_path, monkeypatch)
    before = dropped(graph, owner)
    path.unlink()
    for given in (path, None):
        looked = run_remote(
            args("audit", owner, **{**base, "file": given}, request_id=request), client
        )
        assert [part["state"] for part in looked["parts"]][0] == "applied"
        assert looked["file_matches_manifest"] is None and looked["corrections"] is None
    huge = {"id": "drop-0", "drop": True, "reason": "x" * client.service.max_request_bytes}
    path.write_text(json.dumps(huge), encoding="utf-8")
    looked = run_remote(args("audit", owner, **base, request_id=request), client)
    assert looked["file_matches_manifest"] is False
    assert [part["state"] for part in looked["parts"]][0] == "applied"
    with pytest.raises(NotSent):
        run_remote(args("audit", owner, **{**base, "finish": True}, request_id=request), client)
    path.write_text("not json\n", encoding="utf-8")
    looked = run_remote(args("audit", owner, **base, request_id=request), client)
    assert looked["file_matches_manifest"] is None
    path.unlink()
    finish = {**base, "finish": True}
    with pytest.raises(NotSent, match="cannot be read"):
        run_remote(args("audit", owner, **finish, request_id=request), client)
    with pytest.raises(NotSent, match="needs --file"):
        run_remote(args("audit", owner, **{**finish, "file": None}, request_id=request), client)
    assert dropped(graph, owner) == before


def test_an_audit_part_of_another_batch_or_a_part_read_as_a_batch_is_refused(
    graph: GraphStore, placed: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    owner, _ = placed
    client, path, base, request = cut_short(graph, owner, tmp_path, monkeypatch)
    before = dropped(graph, owner)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    second = _parts(rows, client.service.max_request_bytes)[1]
    body = {"batch": "another-batch", "part": 2, "rows": second}
    with pytest.raises(SetupError, match="HTTP 409"):
        client.write(client.service.audit_command_path, body, Write(f"{request}p2"))
    with pytest.raises(ServiceFailed, match="409"):
        run_remote(args("audit", owner, **base, request_id=f"{request}p1"), client)
    assert dropped(graph, owner) == before


def test_a_write_without_a_request_id_and_a_misrouted_card_or_picture_are_refused(
    graph: GraphStore, placed: tuple[str, str]
) -> None:
    owner, _ = placed
    client = graph_commands(graph, owner)
    service = client.service
    move = {"name": "x", "operation": "promote", "statement": "s", "reason": "r"}
    with pytest.raises(SetupError, match="HTTP 422.*needs a request id"):
        client.write(service.card_command_path, move, Write(None))
    with pytest.raises(SetupError, match="HTTP 422.*cards route"):
        client.write(
            service.card_command_path, {"name": "x", "operation": "read"}, Write("cardread1")
        )
