"""An assistant's pictures (the source project images port, alignment feature 10, 2026-11-28)."""

import argparse
import base64
import json
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from search_fixtures import SearchHTTP

from anamnema.archive_mongo import MongoArchive
from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.image_cli import run_image
from anamnema.image_policy import ImagePolicy, image_policy, recognise
from anamnema.images import CURRENT, DISCARDED, REPLACED, ImageRecords
from anamnema.images_capture import PasteCapture, stop_line
from anamnema.ingest_config import archive_settings
from anamnema.manual_memory import Entry, remember
from anamnema.memory_sources import SourceLookup
from anamnema.note_pictures import attach_pictures
from anamnema.recall_hook import note_lines, recall_policy
from anamnema.search_services import CPUEncoder, LocalJSON, load_search_services
from anamnema.setup_config import Endpoint, SetupError
from anamnema.source_display import SourceDisplay
from anamnema.source_policy import source_policy
from anamnema.speech_policy import speech_policy
from anamnema.substrates.claude_speech import ClaudeSpeechReader
from anamnema.window_store import WindowStore

PNG = b"\x89PNG\r\n\x1a\n" + b"a picture of the rack"
OTHER_PNG = b"\x89PNG\r\n\x1a\n" + b"another picture"


@pytest.fixture
def pictures(graph: Any, tmp_path: Path) -> Iterator[tuple[str, ImageRecords]]:
    root = tmp_path / "images"
    root.mkdir()
    policy = image_policy().model_copy(update={"root": root, "pending_dir": tmp_path / "pending"})
    with SearchHTTP() as server:
        search = load_search_services().model_copy(update={"dimensions": 4})
        connection = LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            search,
            "fixture-search-token",
            search.timeout_seconds,
        )
        records = ImageRecords(graph, policy, CPUEncoder(connection))
        records.ensure_schema()
        yield "pictures-" + uuid.uuid4().hex[:12], records


def test_the_same_bytes_are_one_picture_seen_twice(pictures: Any) -> None:
    instance, records = pictures
    first = records.add(instance, PNG, "screenshot", "the rack", "added by hand")
    again = records.add(instance, PNG, "screenshot", "said differently", "pasted")
    assert first["id"] == again["id"]
    assert again["description"] == "the rack"
    path = records.policy.root / first["path"]
    assert path.read_bytes() == PNG
    assert first["path"].startswith(f"{instance}/screenshot/")
    sightings = records.store.read(
        f"MATCH (s:{records.sighting})-[:OF]->(i {{id: $id}}) RETURN count(s) AS n", id=first["id"]
    )
    assert sightings[0]["n"] == 2
    assert [i["id"] for i in records.images(instance, "screenshot")] == [first["id"]]


def test_a_shared_picture_goes_once_no_one_holds_it(pictures: Any) -> None:
    instance, records = pictures
    other = instance + "-b"
    shared = records.add(instance, PNG, "family", "us", "added by hand", shared_with=(other,))
    assert shared["place"] == "shared"
    assert set(shared["holders"]) == {instance, other}
    kept = records.discard(instance, shared["id"], "not mine to keep")
    assert kept["status"] == CURRENT
    assert (records.policy.root / shared["path"]).is_file()
    gone = records.discard(other, shared["id"], "not needed")
    assert gone["status"] == DISCARDED
    assert not (records.policy.root / shared["path"]).exists()
    record, data = records.get(instance, shared["id"])  # a past holder still reads its record
    assert record["discard_reason"] == "not needed"
    assert data is None
    with pytest.raises(Exception, match="not"):
        records.get(instance + "-never", shared["id"])


def test_identity_is_never_replaced_and_a_replaced_picture_points_on(pictures: Any) -> None:
    instance, records = pictures
    face = records.add(instance, PNG, "identity", "my face", "added by hand")
    with pytest.raises(SetupError, match="never replaced"):
        records.discard(instance, face["id"], "no")
    moved = records.rekind(instance, face["id"], "reference", "a sketch, not identity")
    assert moved["kind"] == "reference"
    assert moved["kinds_before"] == ["identity: a sketch, not identity"]
    assert not (records.policy.root / face["path"]).exists()
    new = records.replace(instance, face["id"], OTHER_PNG, "the newer sketch", "added by hand")
    old, data = records.get(instance, face["id"])
    assert old["status"] == REPLACED
    assert old["replaced_by"] == new["id"]
    assert data is None


def test_bytes_and_folders_are_checked() -> None:
    policy = image_policy()
    with pytest.raises(SetupError, match="not one of"):
        recognise(b"GIF? no, plain text", policy)
    assert recognise(PNG, policy).ext == "png"
    relative_root_json = json.dumps({**policy.model_dump(mode="json"), "root": "relative/images"})
    with pytest.raises(ValueError, match="absolute"):
        ImagePolicy.model_validate_json(relative_root_json)
    with pytest.raises(SetupError, match="no root"):
        policy.kept_root()


def test_a_note_brings_its_picture_and_a_question_finds_one(
    pictures: Any, disposable_mongo: Any
) -> None:
    instance, records = pictures
    graph = records.store
    _, client = disposable_mongo
    archive = MongoArchive(client["pictures_" + uuid.uuid4().hex], archive_settings())
    display = SourceDisplay(
        WindowStore(archive, source_policy()), ClaudeSpeechReader(speech_policy())
    )
    sources = SourceLookup(
        archive, graph.settings.max_items, graph.settings.max_source_bytes, display
    )
    services = (graph, archive, sources, records.encoder)
    note = remember(services, speech_policy(), instance, Entry("fact", "The rack is full.", "me"))
    rack = records.add(instance, PNG, "screenshot", "the server rack", "added by hand")
    far = records.add(instance, OTHER_PNG, "screenshot", "fourteen cables", "added by hand")
    records.link_note(instance, rack["id"], note["note"])
    found = {"notes": [{"id": note["note"], "kind": "fact", "text": "The rack is full."}]}
    plain = attach_pictures(found, records, instance, "is the rack full", 1)
    where = str(records.policy.root / rack["path"])
    assert plain["notes"][0]["pictures"][0]["where"] == where
    assert len(plain["notes"]) == 1
    asked = attach_pictures(found, records, instance, "show me the picture of the rack", 1)
    extra = [n for n in asked["notes"] if n["kind"] == "picture"]
    assert [n["id"] for n in extra] == [rack["id"]]  # "fourteen cables" is under the floor
    assert far["id"] not in {n["id"] for n in asked["notes"]}
    lines, _ = note_lines(asked["notes"], recall_policy(), 10_000)
    assert lines[0].startswith(f"- [fact; picture: {where}] The rack is full.")
    assert lines[1] == f"- [picture; picture: {where}] the server rack [{rack['id']}]"
    assert records.unlink_note(instance, rack["id"], note["note"])
    assert not attach_pictures(found, records, instance, "rack", 1)["notes"][0].get("pictures")


def test_a_picture_shows_entities_in_two_roles(pictures: Any) -> None:
    instance, records = pictures
    cards = CardGraph(records.store, card_policy())
    cards.create(instance, "Antonio", "person", "fixture")
    shot = records.add(instance, PNG, "screenshot", "a screen", "added by hand")
    records.link_entity(instance, shot["id"], "Antonio", "appears_in")
    with pytest.raises(SetupError, match="role"):
        records.link_entity(instance, shot["id"], "Antonio", "owner")
    with pytest.raises(Exception, match="not"):
        records.link_entity(instance, shot["id"], "Nobody", "taken_for")


def _paste_line(data: bytes) -> str:
    block = {"type": "image", "source": {"type": "base64", "data": base64.b64encode(data).decode()}}
    record = {
        "type": "user",
        "uuid": "r1",
        "timestamp": "2026-11-28T16:00:00Z",
        "imagePasteIds": [1],
        "message": {"role": "user", "content": [block, {"type": "text", "text": "look"}]},
    }
    return json.dumps(record) + "\n"


def test_a_pasted_picture_waits_then_is_kept(pictures: Any, tmp_path: Path) -> None:
    instance, records = pictures
    transcript = tmp_path / "t.jsonl"
    transcript.write_text(_paste_line(OTHER_PNG), encoding="utf-8")
    payload = {"session_id": "s1", "transcript_path": str(transcript)}
    assert stop_line(payload, records.policy, instance) == ""  # a new session starts at its end
    with transcript.open("a", encoding="utf-8") as handle:
        handle.write(_paste_line(PNG))
    line = stop_line(payload, records.policy, instance)
    assert "1 pasted picture(s) wait" in line
    assert f"--instance {instance}" in line
    waiting = PasteCapture(records.policy).pending()
    assert [p.sha256 for p in waiting] == [recognise(PNG, records.policy).sha256]
    args = argparse.Namespace(
        instance=instance,
        action="keep",
        pending=waiting[0].sha256,
        kind="screenshot",
        description="the pasted rack",
    )
    kept = run_image(args, records.store, records.encoder, (records.policy, records.speech))
    assert kept["description"] == "the pasted rack"
    assert kept["holders"] == [instance]
    assert stop_line(payload, records.policy, instance) == ""  # decided, never saved again
    assert not PasteCapture(records.policy).pending()


def test_a_held_turn_still_asks_for_a_pasted_picture(tmp_path: Path, monkeypatch: Any) -> None:
    """the source project ``stop_context`` asks while any paste waits, a turn already held included."""
    from test_turn_review import _deployment, _notes, _stop

    from anamnema import recall_hook, turn_review

    monkeypatch.setattr(recall_hook, "service_bearer", lambda _d, _s: "fixture-bearer")
    images = tmp_path / "images.json"
    policy = image_policy().model_copy(update={"pending_dir": tmp_path / "pending"})
    images.write_text(policy.model_dump_json(), encoding="utf-8")
    review = turn_review.turn_review_policy().model_copy(
        update={"review_every_turns": 1000, "images_policy": images}
    )
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("", encoding="utf-8")
    first = turn_review.run_review(_stop(tmp_path), _deployment(tmp_path), None, review, _notes())
    assert first == {}
    transcript.write_text(_paste_line(PNG), encoding="utf-8")
    held = _stop(tmp_path, stop_hook_active=True)
    answer = turn_review.run_review(held, _deployment(tmp_path), None, review, _notes())
    assert answer["decision"] == "block"
    assert "1 pasted picture(s) wait" in answer["reason"]
    assert "memory housekeeping performed" in answer["reason"]


def test_one_failed_picture_read_keeps_the_other_and_the_notes(pictures: Any) -> None:
    """The linked lookup and the search by meaning fail apart (the source project)."""
    instance, records = pictures
    linked = {"n1": [{"id": "a", "kind": "screenshot", "description": "x", "path": "p"}]}
    found = {"notes": [{"id": "n1", "kind": "fact", "text": "a note"}]}

    def broken(*_args: Any) -> Any:
        raise RuntimeError("encoder down")

    records.for_notes = lambda _i, _n: linked
    records.find = broken
    answer = attach_pictures(found, records, instance, "the picture of the rack", 1)
    assert answer["notes"][0]["pictures"][0]["id"] == "a"
    assert len(answer["notes"]) == 1
    assert answer["pictures"] == "not read: searched: encoder down"
    records.for_notes = broken
    records.find = lambda _i, _q: [{"id": "b", "description": "the rack", "score": 0.99}]
    answer = attach_pictures(found, records, instance, "the picture of the rack", 1)
    assert "pictures" not in answer["notes"][0]
    assert answer["notes"][1]["id"] == "b"
    assert answer["pictures"] == "not read: linked: encoder down"


def test_a_description_holding_a_secret_is_refused(pictures: Any) -> None:
    """A description is delivered in recall lines, so remember's check holds."""
    instance, records = pictures
    with pytest.raises(SetupError, match="secret"):
        records.add(instance, PNG, "screenshot", "login password=example-value", "by hand")
    assert not records.images(instance)
    shot = records.add(instance, PNG, "screenshot", "the rack", "added by hand")
    with pytest.raises(SetupError, match="secret"):
        records.describe(instance, shot["id"], "token=other-example on screen")
    with pytest.raises(SetupError, match="secret"):
        records.replace(instance, shot["id"], OTHER_PNG, "password=example-value", "by hand")
    assert records.get(instance, shot["id"])[0]["description"] == "the rack"
