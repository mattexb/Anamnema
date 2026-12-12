"""A picture's kind change or discard through the service: the plan is kept with the request's
receipt before any file is touched; an interruption converges on ``--finish`` or a replay; a
file another holder still needs is never removed."""

import hashlib
import threading
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_images import OTHER_PNG, PNG
from test_images import pictures as pictures
from test_picture_transfer import chunk, client_of, image, upload

from anamnema.graph_store import MemoryConflict, StoreUnavailable
from anamnema.images import ImageRecords
from anamnema.memory_client import Write
from anamnema.remote_cli import run_remote
from anamnema.setup_config import SetupError

__all__ = ["pictures"]


def _file(records: ImageRecords, image_id: str) -> Path:
    path = records.store.read(
        f"MATCH (i:{records.image} {{id:$id}}) RETURN i.path AS path", id=image_id
    )[0]["path"]
    return records.policy.kept_root() / str(path)


def _change(client: Any, request_id: str, finish: bool = False, **body: Any) -> dict[str, Any]:
    return client.write(
        client.service.image_command_path, body, Write(request_id, finish=finish, expect=("id",))
    )


def test_a_kind_change_moves_the_file_through_the_service(pictures: Any) -> None:
    instance, records = pictures
    shot = records.add(instance, PNG, "screenshot", "the rack", "added by hand")
    before = _file(records, shot["id"])
    asked = image(instance, "rekind", id=shot["id"], kind="reference", reason="a sketch")
    moved = run_remote(asked, client_of(records, instance))
    after = _file(records, shot["id"])
    assert moved["kind"] == "reference" and after.is_file() and not before.exists()


def test_a_change_cut_before_its_record_converges_on_finish(
    pictures: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    shot = records.add(instance, PNG, "screenshot", "the rack", "added by hand")
    before = _file(records, shot["id"])
    real = ImageRecords.commit_rekind

    def lost(self: ImageRecords, plan: dict[str, Any], reason: str) -> dict[str, Any]:
        raise StoreUnavailable("fixture: the store went away before the record changed")

    monkeypatch.setattr(ImageRecords, "commit_rekind", lost)
    body = {"action": "rekind", "id": shot["id"], "kind": "reference", "reason": "a sketch"}
    with pytest.raises(SetupError):
        _change(client, "rk1", **body)
    # The intent was kept and the new file written; nothing was removed.
    assert before.is_file()
    assert (
        records.store.read(
            f"MATCH (i:{records.image} {{id:$id}}) RETURN i.kind AS kind", id=shot["id"]
        )[0]["kind"]
        == "screenshot"
    )
    monkeypatch.setattr(ImageRecords, "commit_rekind", real)
    done = _change(client, "rk1", finish=True, **body)
    assert done["kind"] == "reference" and _file(records, shot["id"]).is_file()
    assert not before.exists()


def test_a_release_cut_short_converges_on_replay(
    pictures: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    shot = records.add(instance, OTHER_PNG, "screenshot", "the cables", "added by hand")
    before = _file(records, shot["id"])
    real = ImageRecords.release
    monkeypatch.setattr(ImageRecords, "release", lambda *_: (_ for _ in ()).throw(OSError("x")))
    body = {"action": "rekind", "id": shot["id"], "kind": "reference", "reason": "moved"}
    with pytest.raises(SetupError):
        _change(client, "rk2", **body)
    assert before.is_file()  # committed, but the old file is still there
    monkeypatch.setattr(ImageRecords, "release", real)
    again = _change(client, "rk2", **body)
    assert again["kind"] == "reference" and not before.exists()


def test_a_discard_keeps_the_file_while_another_holder_needs_it(pictures: Any) -> None:
    instance, records = pictures
    other = instance + "-other"
    # Bytes of its own: a shared picture's id is its content, and the graph outlives this test.
    own = PNG + uuid.uuid4().bytes
    shot = records.add(instance, own, "screenshot", "the rack", "added by hand", None, (other,))
    kept = _file(records, shot["id"])
    first = _change(
        client_of(records, instance), "dc1", action="discard", id=shot["id"], reason="x"
    )
    assert first["holders"] == [other] and first["released"] is None and kept.is_file()
    last = _change(client_of(records, other), "dc2", action="discard", id=shot["id"], reason="y")
    assert last["holders"] == [] and not kept.exists()


def test_a_release_keeps_a_file_a_record_holds_again(pictures: Any) -> None:
    instance, records = pictures
    own = PNG + uuid.uuid4().bytes
    shot = records.add(instance, own, "screenshot", "the desk", "added by hand")
    kept = _file(records, shot["id"])
    records.removals = []  # the service's road: the file is let go only after the answer
    records.discard(instance, shot["id"], "not needed")
    assert records.removals == [shot["path"]] and kept.is_file()
    records.add(instance, own, "screenshot", "the desk again", "pasted")  # held again meanwhile
    assert records.release(str(shot["path"])) is False and kept.is_file()


def test_a_kind_change_planned_before_the_picture_moved_is_refused(pictures: Any) -> None:
    instance, records = pictures
    shot = records.add(instance, PNG + uuid.uuid4().bytes, "screenshot", "a sketch", "by hand")
    first = records.rekind_plan(instance, shot["id"], "reference")
    stale = records.rekind_plan(instance, shot["id"], "diagram")
    records.stage_rekind(first)
    records.stage_rekind(first)  # staged again after an interruption: the new file is reused
    records.commit_rekind(first, "a reference")
    records.stage_rekind(stale)
    with pytest.raises(MemoryConflict, match="moved, changed or was let go since its kind change"):
        records.commit_rekind(stale, "a diagram")
    assert _file(records, shot["id"]).parent.name == "reference"


def test_the_picture_route_refuses_a_change_without_what_it_needs(pictures: Any) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    with pytest.raises(SetupError, match="needs --id and --reason"):
        _change(client, "noreason1", action="discard", id="shared:x")
    with pytest.raises(SetupError, match="needs --kind"):
        _change(client, "nokind1", action="rekind", id="shared:x", reason="r")
    shot = records.add(instance, PNG + uuid.uuid4().bytes, "screenshot", "a desk", "by hand")
    described = client.write(
        client.service.image_command_path,
        {"action": "describe", "id": shot["id"], "description": "the desk, tidied"},
        Write("describe1"),
    )
    assert described["id"] == shot["id"]


def test_a_cleanup_never_removes_a_file_a_publisher_is_committing(
    pictures: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, records = pictures
    last, publisher = instance + "-b", instance + "-c"
    own = PNG + uuid.uuid4().bytes
    shared = records.add(instance, own, "family", "us", "by hand", None, (last,))
    records.discard(instance, shared["id"], "not mine")  # one holder is left
    path = records.policy.kept_root() / str(shared["path"])
    sha = hashlib.sha256(own).hexdigest()
    uploading = client_of(records, publisher)
    upload(uploading, sha, "race1", len(own))
    chunk(uploading, "race1", 0, own)
    held_release, let_release, added, let_commit = (threading.Event() for _ in range(4))
    real_release, real_add = records.release, ImageRecords.add

    def paused_release(relative: str) -> bool:
        held_release.set()
        assert let_release.wait(10)
        return real_release(relative)

    def paused_add(self: ImageRecords, *args: Any, **kwargs: Any) -> dict[str, Any]:
        found = real_add(self, *args, **kwargs)
        added.set()
        assert let_commit.wait(10)  # inside the publish transaction, before its commit
        return found

    monkeypatch.setattr(records, "release", paused_release)
    monkeypatch.setattr(ImageRecords, "add", paused_add)
    body = {"action": "add", "kind": "family", "upload": "race1", "sha256": sha}
    body["shared_with"] = [instance + "-d"]
    errors: list[BaseException] = []

    def run(work: Any) -> None:
        try:
            work()
        except BaseException as exc:  # reported by the test, not lost in the thread
            errors.append(exc)

    dropping = threading.Thread(
        target=run,
        args=(
            lambda: _change(
                client_of(records, last),
                "drop1",
                action="discard",
                id=shared["id"],
                reason="no one needs it",
            ),
        ),
    )
    dropping.start()
    assert held_release.wait(10)  # the last holder's discard is committed, its cleanup open
    publishing = threading.Thread(
        target=run,
        args=(lambda: uploading.write(uploading.service.image_command_path, body, Write("race2")),),
    )
    publishing.start()
    added.wait(1)  # with the lock the publish cannot reach its write yet
    let_release.set()
    dropping.join(10)
    let_commit.set()
    publishing.join(10)
    assert not errors
    holders = records.store.read(
        f"MATCH (i:{records.image} {{id: $id}}) RETURN i.holders AS holders", id=shared["id"]
    )[0]["holders"]
    assert publisher in holders
    assert path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha


def test_a_kind_change_whose_holder_left_or_let_it_go_leaves_the_record_unchanged(
    pictures: Any,
) -> None:
    instance, records = pictures
    other = instance + "-other"
    shared = records.add(
        instance, PNG + uuid.uuid4().bytes, "family", "us", "by hand", None, (other,)
    )
    plan = records.rekind_plan(instance, shared["id"], "reference")
    records.stage_rekind(plan)
    records.discard(instance, shared["id"], "not mine")  # left, the path unchanged
    with pytest.raises(MemoryConflict, match="let go since its kind change was planned"):
        records.commit_rekind(plan, "a reference")
    mine = records.add(instance, PNG + uuid.uuid4().bytes, "screenshot", "a desk", "by hand")
    stale = records.rekind_plan(instance, mine["id"], "reference")
    records.stage_rekind(stale)
    records.discard(instance, mine["id"], "not needed")  # discarded, the path unchanged
    with pytest.raises(MemoryConflict, match="let go since its kind change was planned"):
        records.commit_rekind(stale, "a reference")
    for kept in (shared, mine):
        row = records.store.read(
            f"MATCH (i:{records.image} {{id: $id}}) RETURN i.kind AS kind, i.path AS path",
            id=kept["id"],
        )[0]
        assert (row["kind"], row["path"]) == (kept["kind"], kept["path"])


def test_a_different_picture_at_the_target_is_never_staged(pictures: Any) -> None:
    instance, records = pictures
    shot = records.add(instance, PNG + uuid.uuid4().bytes, "screenshot", "a desk", "by hand")
    plan = records.rekind_plan(instance, shot["id"], "reference")
    target = records.policy.kept_root() / str(plan["to"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(OTHER_PNG)  # a valid picture, not the planned one
    with pytest.raises(MemoryConflict, match="not the planned picture"):
        records.stage_rekind(plan)
    assert target.read_bytes() == OTHER_PNG
    assert _file(records, shot["id"]).parent.name == "screenshot"
