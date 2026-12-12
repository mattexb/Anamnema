"""Picture transfer refusals the main tests do not reach: an upload begun or continued without
what it needs, a publish of an upload never begun, a file that cannot be read or written here, a
download that stops short, and a pasted picture kept or dropped without what that needs."""

import hashlib
from pathlib import Path
from typing import Any

import pytest
from test_images import pictures as pictures
from test_images_capture_coverage import append, paste, transcript
from test_picture_transfer import BIG, client_of, image, publish

from anamnema import memory_service
from anamnema.images_capture import PasteCapture
from anamnema.memory_client import Write
from anamnema.remote_cli import run_remote
from anamnema.setup_config import SetupError

__all__ = ["pictures"]


def test_an_upload_without_what_it_needs_is_refused(pictures: Any) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    path = client.service.image_upload_path
    with pytest.raises(SetupError, match="HTTP 422.*size and sha256"):
        client.write(path, {"action": "begin", "upload": "u1"}, Write(None))
    over = records.policy.max_bytes + 1
    with pytest.raises(SetupError, match="HTTP 422.*more than"):
        body = {"action": "begin", "upload": "u1", "size": over, "sha256": "a" * 64}
        client.write(path, body, Write(None))
    with pytest.raises(SetupError, match="HTTP 422.*offset and its data"):
        client.write(path, {"action": "chunk", "upload": "u1"}, Write(None))
    with pytest.raises(SetupError, match="HTTP 422.*not base64"):
        client.write(
            path, {"action": "chunk", "upload": "u1", "offset": 0, "data": "!!"}, Write(None)
        )
    with pytest.raises(SetupError, match="HTTP 422.*never begun"):
        publish(client, "never-begun", "b" * 64, "pubnever1")


def test_a_file_that_cannot_be_read_or_written_here_is_refused(
    pictures: Any, tmp_path: Path
) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    with pytest.raises(SetupError, match="need --file"):
        run_remote(image(instance, "add", kind="screenshot", description="d"), client)
    absent = tmp_path / "absent.png"
    with pytest.raises(SetupError, match="reading"):
        run_remote(image(instance, "add", kind="screenshot", description="d", file=absent), client)
    kept = records.add(instance, BIG, "screenshot", "the rack", "added by hand")
    nowhere = tmp_path / "no-such-folder" / "x.png"
    with pytest.raises(SetupError, match="writing"):
        run_remote(image(instance, "show", id=kept["id"], out=nowhere), client)


def test_a_download_that_stops_short_is_never_written(
    pictures: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    kept = records.add(instance, BIG, "screenshot", "the rack", "added by hand")
    answer = memory_service.download

    def short(*given: Any) -> dict[str, Any]:
        part = answer(*given)
        return {**part, "data": "" if part.get("offset") else part["data"]}

    monkeypatch.setattr(memory_service, "download", short)
    out = tmp_path / "x.png"
    with pytest.raises(SetupError, match="incomplete or changed"):
        run_remote(image(instance, "show", id=kept["id"], out=out), client)
    assert not out.exists()
    assert hashlib.sha256(BIG).hexdigest() == kept["sha256"]


def test_a_pasted_picture_is_kept_or_dropped_only_with_what_that_needs(
    pictures: Any, tmp_path: Path
) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    capture = PasteCapture(records.policy)
    path = transcript(tmp_path)
    capture.capture("s1", path)
    append(path, paste(BIG))
    assert capture.capture("s1", path) == 1
    policy = tmp_path / "images.json"
    policy.write_text(records.policy.model_dump_json(), encoding="utf-8")
    digest = run_remote(image(instance, "pending", images_config=policy), client)["pending"][0][
        "sha256"
    ]
    with pytest.raises(SetupError, match="needs --pending"):
        run_remote(image(instance, "drop", images_config=policy), client)
    with pytest.raises(SetupError, match="needs --reason"):
        run_remote(image(instance, "drop", pending=digest, images_config=policy), client)
    with pytest.raises(SetupError, match="needs --kind and --description"):
        run_remote(image(instance, "keep", pending=digest, images_config=policy), client)
    dropped = run_remote(
        image(instance, "drop", pending=digest, reason="not useful", images_config=policy), client
    )
    assert dropped == {"sha256": digest, "dropped": True, "reason": "not useful"}
    assert run_remote(image(instance, "pending", images_config=policy), client) == {"pending": []}


def test_a_publish_without_its_upload_kind_or_id_is_refused(pictures: Any) -> None:
    instance, records = pictures
    client = client_of(records, instance)
    path, staged = client.service.image_command_path, {"upload": "u1", "sha256": "c" * 64}
    for number, (body, why) in enumerate(
        [
            ({"action": "add", "kind": "screenshot"}, "needs its id and sha256"),
            ({"action": "add", **staged}, "needs --kind"),
            ({"action": "replace", "kind": "screenshot", **staged}, "needs --id"),
        ]
    ):
        with pytest.raises(SetupError, match=f"HTTP 422.*{why}"):
            client.write(path, body, Write(f"publishbad{number}"))
