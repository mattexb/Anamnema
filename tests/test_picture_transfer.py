"""Picture bytes through the memory service: bounded chunks staged per instance and upload id,
published once only when whole and matching their digest, and downloads pinned to one digest."""

import argparse
import base64
import hashlib
import threading
from pathlib import Path
from typing import Any

import pytest
from service_fixtures import graph_commands
from test_images import pictures as pictures
from test_images_capture_coverage import append, paste, transcript
from test_typed_writes import Gateway

from anamnema import memory_service, picture_transfer, receipts
from anamnema.images import ImageFiles
from anamnema.images_capture import PasteCapture
from anamnema.memory_client import MemoryClient, Unresolved, Write
from anamnema.remote_cli import run_remote, through_service
from anamnema.setup_config import SetupError

__all__ = ["pictures"]

BOUND = 4096  # a request carries at most this: chunks of 2048 bytes
BIG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 24  # about three chunks
OTHER = b"\x89PNG\r\n\x1a\n" + bytes(reversed(range(256))) * 20


def client_of(records: Any, instance: str) -> Any:
    return graph_commands(
        records.store, instance, pictures=records, limits={"max_request_bytes": BOUND}
    )


def image(instance: str, action: str, **fields: Any) -> argparse.Namespace:
    base = {
        "id": None,
        "kind": None,
        "query": None,
        "note": None,
        "entity": None,
        "role": None,
        "description": "",
        "reason": None,
        "file": None,
        "out": None,
        "origin": "added by hand",
        "session": None,
        "shared_with": "",
        "pending": None,
        "request_id": None,
    }
    return argparse.Namespace(
        command="image", instance=instance, action=action, **{**base, **fields}
    )


def staged(records: Any, instance: str) -> list[Path]:
    root = records.policy.kept_root() / ".uploads"
    if not root.exists():
        return []
    return [path for path in root.rglob("*") if path.is_file() and path.name != ".lock"]


def test_a_picture_larger_than_a_request_goes_up_and_comes_down_whole(
    pictures: Any, tmp_path: Path
) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    source = tmp_path / "rack.png"
    source.write_bytes(BIG)
    add = image(instance, "add", file=source, kind="screenshot", description="the rack")
    assert through_service(add)
    kept = run_remote(add, client)
    assert kept["sha256"] == hashlib.sha256(BIG).hexdigest() and kept["bytes"] == len(BIG)
    assert staged(records, instance) == []  # the staging files go once published
    out = tmp_path / "back.png"
    shown = run_remote(image(instance, "show", id=kept["id"], out=out), client)
    assert out.read_bytes() == BIG and shown["written_to"] == str(out)


def test_the_same_file_added_twice_is_one_picture_seen_twice(pictures: Any, tmp_path: Path) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    source = tmp_path / "rack.png"
    source.write_bytes(BIG)
    add = image(instance, "add", file=source, kind="screenshot", description="the rack")
    first = run_remote(add, client)
    second = run_remote(add, client)  # the same file again, under a new request id
    assert second["id"] == first["id"]
    sightings = records.store.read(
        f"MATCH (s:{records.sighting})-[:OF]->(i:{records.image} {{id:$id}}) RETURN count(s) AS n",
        id=first["id"],
    )[0]["n"]
    assert sightings == 2


def upload(client: Any, digest: str, upload_id: str, size: int) -> dict[str, Any]:
    body = {"action": "begin", "upload": upload_id, "size": size, "sha256": digest}
    return client.write(client.service.image_upload_path, body, Write(None))


def chunk(client: Any, upload_id: str, offset: int, data: bytes) -> dict[str, Any]:
    body = {
        "action": "chunk",
        "upload": upload_id,
        "offset": offset,
        "data": base64.b64encode(data).decode("ascii"),
    }
    return client.write(client.service.image_upload_path, body, Write(None))


def publish(client: Any, upload_id: str, digest: str, request_id: str) -> dict[str, Any]:
    body = {"action": "add", "kind": "screenshot", "upload": upload_id, "sha256": digest}
    return client.write(client.service.image_command_path, body, Write(request_id))


def test_an_upload_is_refused_out_of_order_incomplete_or_mismatched(pictures: Any) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    digest = hashlib.sha256(BIG).hexdigest()
    begun = upload(client, digest, "up1", len(BIG))
    size = begun["chunk_bytes"]
    assert size == BOUND // 2 and begun["received"] == 0
    assert upload(client, digest, "up1", len(BIG))["received"] == 0  # the same begin again
    with pytest.raises(SetupError, match="HTTP 409"):
        upload(client, "0" * 64, "up1", len(BIG))
    assert chunk(client, "up1", 0, BIG[:size])["received"] == size
    assert chunk(client, "up1", 0, BIG[:size])["received"] == size  # replayed, unchanged
    with pytest.raises(SetupError, match="HTTP 409"):
        chunk(client, "up1", 2 * size, BIG[2 * size : 3 * size])
    with pytest.raises(SetupError, match="HTTP 409"):
        chunk(client, "up1", 0, OTHER[:size])
    with pytest.raises(SetupError, match="HTTP 422.*not whole"):
        publish(client, "up1", digest, "pub1")
    with pytest.raises(SetupError, match="HTTP 422.*another sha256"):
        publish(client, "up1", "f" * 64, "pub2")
    with pytest.raises(SetupError, match="HTTP 422.*1 to"):
        chunk(client, "up1", size, BIG[size : 2 * size + 1])
    with pytest.raises(SetupError, match="HTTP 422.*never begun"):
        chunk(client, "never", 0, BIG[:10])
    assert records.images(instance) == []
    offset = size
    while offset < len(BIG):
        offset = chunk(client, "up1", offset, BIG[offset : offset + size])["received"]
    first = publish(client, "up1", digest, "pub3")
    again = publish(client, "up1", digest, "pub3")  # the staging is gone; the receipt answers
    assert again == {**first, "replayed": True}


def test_a_download_is_pinned_to_one_digest(pictures: Any, tmp_path: Path) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    kept = records.add(instance, BIG, "screenshot", "the rack", "added by hand")
    pinned = {"id": kept["id"], "sha256": kept["sha256"], "offset": 0, "length": BOUND // 2}
    part = client.read(client.service.image_download_path, pinned)
    assert base64.b64decode(part["data"]) == BIG[: BOUND // 2] and part["size"] == len(BIG)
    with pytest.raises(SetupError, match="HTTP 409"):
        client.read(client.service.image_download_path, {**pinned, "sha256": "a" * 64})
    with pytest.raises(SetupError, match="HTTP 422.*at most"):
        client.read(client.service.image_download_path, {**pinned, "length": BOUND})
    path = records.policy.kept_root() / kept["path"]
    path.write_bytes(BIG[:-1] + b"x")  # the file changed under its record
    with pytest.raises(SetupError, match="HTTP 422.*does not match"):
        client.read(client.service.image_download_path, pinned)
    with pytest.raises(SetupError, match="HTTP 422.*does not match"):
        run_remote(image(instance, "show", id=kept["id"], out=tmp_path / "x.png"), client)
    assert not (tmp_path / "x.png").exists()


def test_a_replaced_pictures_file_goes_only_after_the_commit(
    pictures: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    old = records.add(instance, BIG, "screenshot", "the rack", "added by hand")
    old_file = records.policy.kept_root() / old["path"]
    source = tmp_path / "other.png"
    source.write_bytes(OTHER)
    replace = image(instance, "replace", id=old["id"], file=source, description="the new rack")
    settle = receipts.record

    def dies(*_: Any) -> None:
        raise RuntimeError("the service died before the replace committed")

    monkeypatch.setattr(receipts, "record", dies)
    with pytest.raises(SetupError):
        run_remote(replace, client)
    assert old_file.is_file()  # the rolled-back replace removed nothing
    assert records.get(instance, old["id"])[0]["status"] == "current"
    monkeypatch.setattr(receipts, "record", settle)
    new = run_remote(replace, client)
    assert new["sha256"] == hashlib.sha256(OTHER).hexdigest()
    assert not old_file.exists()


def test_a_pasted_picture_is_kept_through_the_service_and_cleared_here(
    pictures: Any, tmp_path: Path
) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    capture = PasteCapture(records.policy)
    path = transcript(tmp_path)
    capture.capture("s1", path)  # the first read only marks where the transcript is
    append(path, paste(BIG))
    assert capture.capture("s1", path) == 1
    policy_file = tmp_path / "images.json"
    policy_file.write_text(records.policy.model_dump_json(), encoding="utf-8")
    pending = run_remote(image(instance, "pending", images_config=policy_file), client)
    digest = pending["pending"][0]["sha256"]
    keep = image(
        instance,
        "keep",
        pending=digest,
        kind="screenshot",
        description="the rack",
        images_config=policy_file,
    )
    kept = run_remote(keep, client)
    assert kept["sha256"] == digest
    assert run_remote(image(instance, "pending", images_config=policy_file), client) == {
        "pending": []
    }


def test_a_download_whose_bytes_do_not_match_is_never_written(
    pictures: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The client checks the whole picture against the digest itself, whatever the service
    answered: bytes that do not match are never written."""
    instance, records = pictures
    client = client_of(records, instance)
    kept = records.add(instance, BIG, "screenshot", "the rack", "added by hand")
    answer = memory_service.download

    def wrong_bytes(*given: Any) -> dict[str, Any]:
        part = answer(*given)
        return {
            **part,
            "data": base64.b64encode(b"x" * len(base64.b64decode(part["data"]))).decode(),
        }

    monkeypatch.setattr(memory_service, "download", wrong_bytes)
    out = tmp_path / "x.png"
    with pytest.raises(SetupError, match="incomplete or changed"):
        run_remote(image(instance, "show", id=kept["id"], out=out), client)
    assert not out.exists()


def test_a_lost_publish_is_recovered_by_its_id_with_the_source_gone(
    pictures: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The answer to the publish is lost and the file is then removed: the CLI recovers the
    picture by its request id alone, uploads nothing and stages nothing. The service's picture
    files are unavailable meanwhile: a lookup takes no lock and touches no file."""
    instance, records = pictures
    direct = client_of(records, instance)
    gateway = Gateway({"home": direct.service.bind.port}, "home")
    try:
        settings = direct.service.model_copy(
            update={"bind": direct.service.bind.model_copy(update={"port": gateway.port})}
        )
        client = MemoryClient(settings, direct.bearer)
        source = tmp_path / "rack.png"
        source.write_bytes(BIG)
        add = image(instance, "add", file=source, kind="screenshot", description="the rack")
        gateway.lose, gateway.lose_only = True, direct.service.image_command_path
        with pytest.raises(Unresolved, match="--request-id") as lost:
            run_remote(add, client)
        gateway.lose = False
        request = str(lost.value).split("--request-id ")[1].split(";")[0].split()[0]
        source.unlink()
        touched: list[str] = []

        def unavailable(name: str) -> Any:
            def refused(*_a: Any, **_k: Any) -> Any:
                touched.append(name)
                raise SetupError(f"fixture: picture files unavailable ({name})")

            return refused

        for name in ("locked", "read", "write", "remove"):
            monkeypatch.setattr(ImageFiles, name, unavailable(name))
        sent = len(gateway.forwarded)
        looked = run_remote(image(instance, "add", request_id=request), client)
        assert looked["sha256"] == hashlib.sha256(BIG).hexdigest()
        posts = [line for line in gateway.forwarded[sent:] if line.startswith("POST")]
        assert posts == [f"POST {direct.service.image_command_path} -> home"]  # no upload
        kept = image(instance, "keep", request_id=request, pending="not-here")
        assert run_remote(kept, client)["id"] == looked["id"]  # no paste is needed or cleared
        with pytest.raises(SetupError, match="HTTP 404"):
            run_remote(image(instance, "add", request_id="neverpublished"), client)
        assert touched == []  # no lock and no file call for any lookup
        monkeypatch.undo()
        body = {"action": "discard", "id": looked["id"], "reason": "lost answer"}
        client.write(client.service.image_command_path, body, Write("dropped1", expect=("id",)))
        for name in ("locked", "read", "write", "remove"):
            monkeypatch.setattr(ImageFiles, name, unavailable(name))
        again = image(instance, "discard", id=looked["id"], reason="lost answer")
        again.request_id = "dropped1"
        state = run_remote(again, client)  # the request's state and answer, read back
        assert state["state"] == "stored" and state["result"]["id"] == looked["id"]
        assert touched == []
    finally:
        gateway.close()


def test_simultaneous_chunks_advance_once_and_a_conflict_corrupts_nothing(
    pictures: Any,
) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    digest = hashlib.sha256(BIG).hexdigest()
    size = upload(client, digest, "race1", len(BIG))["chunk_bytes"]
    answers: list[Any] = []

    def send(offset: int, data: bytes) -> None:
        try:
            answers.append(chunk(client, "race1", offset, data))
        except SetupError as exc:
            answers.append(exc)

    same = [threading.Thread(target=send, args=(0, BIG[:size])) for _ in range(4)]
    for thread in same:
        thread.start()
    for thread in same:
        thread.join()
    assert [a["received"] for a in answers] == [size] * 4  # advanced once, by one chunk
    answers.clear()
    rivals = [
        threading.Thread(target=send, args=(size, piece))
        for piece in (BIG[size : 2 * size], OTHER[size : 2 * size])
    ]
    for thread in rivals:
        thread.start()
    for thread in rivals:
        thread.join()
    won = [a for a in answers if isinstance(a, dict)]
    lost = [a for a in answers if isinstance(a, SetupError)]
    assert len(won) == 1 and len(lost) == 1 and "HTTP 409" in str(lost[0])
    staged_bytes = next(p for p in staged(records, instance) if p.suffix == ".part").read_bytes()
    assert staged_bytes in (BIG[: 2 * size], BIG[:size] + OTHER[size : 2 * size])


def test_a_download_uses_a_temporary_file_of_its_own(
    pictures: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A temporary file of another call's, in the old fixed place, is never used or
    published; and a download that fails leaves no temporary file behind."""
    instance, records = pictures
    client = client_of(records, instance)
    kept = records.add(instance, BIG, "screenshot", "the rack", "added by hand")
    out = tmp_path / "x.png"
    other = tmp_path / ".x.png.part"
    other.write_bytes(b"another call's unverified bytes")
    run_remote(image(instance, "show", id=kept["id"], out=out), client)
    assert out.read_bytes() == BIG and other.read_bytes() == b"another call's unverified bytes"

    def full(*_: Any) -> None:
        raise OSError("no space left on the device")

    monkeypatch.setattr(picture_transfer.os, "replace", full)
    target = tmp_path / "y.png"
    with pytest.raises(SetupError, match="writing"):
        run_remote(image(instance, "show", id=kept["id"], out=target), client)
    assert not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".y.png")) == []
