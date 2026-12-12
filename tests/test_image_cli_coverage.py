"""``anamnema image``: every action through the parsed command line, on the real store."""

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from image_driver import run_image
from test_images import OTHER_PNG, PNG, _paste_line
from test_images import pictures as pictures

from anamnema.archive_models import digest
from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.image_cli import add_image_arguments
from anamnema.images import ImageRecords
from anamnema.images_capture import PasteCapture
from anamnema.setup_config import SetupError


def _run(instance: str, records: ImageRecords, *argv: str) -> dict[str, Any]:
    parser = argparse.ArgumentParser()
    add_image_arguments(parser)
    parser.add_argument("--instance", default=instance)
    args = parser.parse_args(list(argv))
    return run_image(args, records.store, records.encoder, (records.policy, records.speech))


def _picture(tmp_path: Path, data: bytes, name: str = "shot.png") -> str:
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def test_a_picture_is_added_listed_shown_and_written_out(pictures: Any, tmp_path: Path) -> None:
    instance, records = pictures
    unique = PNG + uuid.uuid4().hex.encode()
    file = _picture(tmp_path, unique)
    added = _run(
        instance,
        records,
        "add",
        "--file",
        file,
        "--kind",
        "screenshot",
        "--description",
        "the server rack",
        "--session",
        "s1",
        "--shared-with",
        " Other-Box , ,",
    )
    assert added["holders"] == [instance, "other-box"]
    assert added["place"] == "shared"
    listed = _run(instance, records, "list", "--kind", "screenshot")
    assert [image["id"] for image in listed["images"]] == [added["id"]]
    found = _run(instance, records, "find", "--query", "the server rack")
    assert [image["id"] for image in found["images"]] == [added["id"]]
    out = tmp_path / "copy.png"
    shown = _run(instance, records, "show", "--id", added["id"], "--out", str(out))
    assert shown["written_to"] == str(out)
    assert out.read_bytes() == unique
    plain = _run(instance, records, "show", "--id", added["id"])
    assert "written_to" not in plain


def test_a_picture_is_described_replaced_moved_and_discarded(pictures: Any, tmp_path: Path) -> None:
    instance, records = pictures
    added = _run(
        instance,
        records,
        "add",
        "--file",
        _picture(tmp_path, PNG),
        "--kind",
        "screenshot",
        "--description",
        "a rack",
    )
    described = _run(
        instance, records, "describe", "--id", added["id"], "--description", "a full rack"
    )
    assert described["description"] == "a full rack"
    moved = _run(
        instance, records, "rekind", "--id", added["id"], "--kind", "reference", "--reason", "ref"
    )
    assert moved["kind"] == "reference"
    new = _run(
        instance,
        records,
        "replace",
        "--id",
        added["id"],
        "--file",
        _picture(tmp_path, OTHER_PNG, "other.png"),
        "--description",
        "a newer rack",
    )
    assert new["kind"] == "reference"
    assert new["id"] != added["id"]
    gone = _run(instance, records, "discard", "--id", new["id"], "--reason", "blurred")
    assert gone["status"] == "discarded"
    assert gone["discard_reason"] == "blurred"
    shown = _run(instance, records, "show", "--id", new["id"], "--out", str(tmp_path / "x.png"))
    assert "written_to" not in shown


def test_a_picture_is_linked_to_an_entity_and_a_note_then_unlinked(
    pictures: Any, tmp_path: Path
) -> None:
    instance, records = pictures
    cards = CardGraph(records.store, card_policy())
    cards.create(instance, "Antonio", "person", "fixture")
    added = _run(
        instance, records, "add", "--file", _picture(tmp_path, PNG), "--kind", "screenshot"
    )
    linked = _run(
        instance,
        records,
        "link",
        "--id",
        added["id"],
        "--entity",
        "Antonio",
        "--role",
        "appears_in",
    )
    assert linked == {"id": added["id"], "entity": "Antonio", "role": "appears_in", "linked": True}
    note = records.store.settings.note_label
    records.store.write(
        lambda tx: tx.run(
            f"CREATE (:{note} {{id: $id, instance: $instance, note_id: 'note-1'}})",
            id=digest([instance, "note-1"]),
            instance=instance,
        ).consume()
    )
    by_note = _run(instance, records, "link", "--id", added["id"], "--note", "note-1")
    assert by_note == {"id": added["id"], "note": "note-1", "linked": True}
    assert records.for_notes(instance, ["note-1"])["note-1"][0]["id"] == added["id"]
    removed = _run(instance, records, "unlink", "--id", added["id"], "--note", "note-1")
    assert removed == {"id": added["id"], "note": "note-1", "removed": True}
    again = _run(instance, records, "unlink", "--id", added["id"], "--note", "note-1")
    assert again["removed"] is False


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (("add", "--kind", "screenshot"), "image add needs --file"),
        (("add", "--file", "x"), "image add needs --kind"),
        (("find",), "image find needs --query"),
        (("show",), "image show needs --id"),
        (("replace", "--id", "x"), "image replace needs --file"),
        (("discard", "--id", "x"), "image discard needs --reason"),
        (("rekind", "--id", "x", "--reason", "r"), "image rekind needs --kind"),
        (("link", "--id", "x", "--entity", "E"), "image link needs --role"),
        (("link", "--id", "x"), "image link needs --note"),
        (("describe", "--id", "x"), "image describe needs --description"),
        (("unlink", "--id", "x"), "image unlink needs --note"),
        (("keep",), "image keep needs --pending"),
        (("drop",), "image drop needs --pending"),
    ],
)
def test_an_action_missing_what_it_needs_says_which_flag(
    pictures: Any, argv: tuple[str, ...], message: str
) -> None:
    instance, records = pictures
    with pytest.raises(SetupError, match=message):
        _run(instance, records, *argv)


def test_a_picture_file_that_cannot_be_read_is_a_setup_error(pictures: Any, tmp_path: Path) -> None:
    instance, records = pictures
    argv = ("add", "--file", str(tmp_path / "absent.png"), "--kind", "screenshot")
    with pytest.raises(SetupError, match="image: reading"):
        _run(instance, records, *argv)


def test_pasted_pictures_are_listed_dropped_or_kept(pictures: Any, tmp_path: Path) -> None:
    instance, records = pictures
    transcript = tmp_path / "t.jsonl"
    transcript.write_text("", encoding="utf-8")
    capture = PasteCapture(records.policy)
    assert capture.capture("s1", transcript) == 0
    transcript.write_text(_paste_line(PNG) + _paste_line(OTHER_PNG), encoding="utf-8")
    assert capture.capture("s1", transcript) == 2
    waiting = _run(instance, records, "pending")["pending"]
    assert len(waiting) == 2
    assert {row["session"] for row in waiting} == {"s1"}
    first, second = waiting[0]["sha256"], waiting[1]["sha256"]
    dropped = _run(instance, records, "drop", "--pending", first, "--reason", "not useful")
    assert dropped == {"sha256": first, "dropped": True, "reason": "not useful"}
    with pytest.raises(SetupError, match="image drop needs --reason"):
        _run(instance, records, "drop", "--pending", second)
    with pytest.raises(SetupError, match="image keep needs --kind, --description"):
        _run(instance, records, "keep", "--pending", second)
    with pytest.raises(SetupError, match="no pasted picture"):
        _run(instance, records, "drop", "--pending", first, "--reason", "again")
    kept = _run(
        instance,
        records,
        "keep",
        "--pending",
        second,
        "--kind",
        "screenshot",
        "--description",
        "pasted cables",
    )
    assert kept["description"] == "pasted cables"
    assert _run(instance, records, "pending") == {"pending": []}
    assert json.loads(json.dumps(kept))["holders"] == [instance]
