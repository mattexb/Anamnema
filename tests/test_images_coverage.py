"""Picture files and records: the failures around writing, reading, linking and replacing."""

from pathlib import Path
from typing import Any

import pytest
from image_driver import rekind
from test_images import OTHER_PNG, PNG
from test_images import pictures as pictures

from anamnema.graph_store import MemoryDenied
from anamnema.image_policy import Picture, image_policy, recognise
from anamnema.images import DISCARDED, ImageFiles, ImageRecords
from anamnema.setup_config import SetupError


def test_pictures_cannot_be_written_into_a_folder_that_does_not_exist(tmp_path: Path) -> None:
    policy = image_policy().model_copy(update={"root": tmp_path / "missing"})
    image_files = ImageFiles(policy)
    recognised_png = recognise(PNG, policy)
    with pytest.raises(SetupError, match="no folder at"):
        image_files.write("a/screenshot/x.png", recognised_png)


def test_a_picture_that_cannot_be_written_says_where(tmp_path: Path) -> None:
    policy = image_policy().model_copy(update={"root": tmp_path})
    picture = recognise(PNG, policy)
    relative = ImageFiles(policy).relative("example", "screenshot", picture)
    blocked = tmp_path / relative
    blocked.parent.mkdir(parents=True)
    blocked.with_name(f".{blocked.name}.part").mkdir()
    image_files = ImageFiles(policy)
    with pytest.raises(SetupError, match="writing example/screenshot"):
        image_files.write(relative, picture)


def test_bytes_that_do_not_match_their_hash_are_not_kept(tmp_path: Path) -> None:
    policy = image_policy().model_copy(update={"root": tmp_path})
    genuine = recognise(PNG, policy)
    forged = Picture(data=genuine.data, sha256="0" * 64, ext=genuine.ext)
    image_files = ImageFiles(policy)
    with pytest.raises(SetupError, match="does not match after writing"):
        image_files.write("example/screenshot/forged.png", forged)


def test_reading_and_removing_a_picture_that_is_gone_or_not_a_file(tmp_path: Path) -> None:
    policy = image_policy().model_copy(update={"root": tmp_path})
    files = ImageFiles(policy)
    with pytest.raises(SetupError, match="reading example/gone.png"):
        files.read("example/gone.png")
    assert files.remove("example/gone.png") is False
    (tmp_path / "example").mkdir()
    with pytest.raises(SetupError, match="removing example"):
        files.remove("example")


def test_finding_by_meaning_needs_the_encoder(pictures: Any) -> None:
    instance, records = pictures
    bare = ImageRecords(records.store, records.policy)
    with pytest.raises(SetupError, match="needs the encoder"):
        bare.find(instance, "the rack")


def test_a_note_that_is_not_the_assistants_is_not_linked(pictures: Any) -> None:
    instance, records = pictures
    shot = records.add(instance, PNG, "screenshot", "the rack", "added by hand")
    with pytest.raises(MemoryDenied, match="is not"):
        records.link_note(instance, shot["id"], "no-such-note")


def test_a_description_is_corrected_with_and_without_the_encoder(pictures: Any) -> None:
    instance, records = pictures
    shot = records.add(instance, PNG, "screenshot", "the rack", "added by hand")
    assert records.describe(instance, shot["id"], "the full rack") == {
        "id": shot["id"],
        "description": "the full rack",
    }
    found = records.find(instance, "the full rack")
    assert [image["id"] for image in found] == [shot["id"]]
    bare = ImageRecords(records.store, records.policy)
    assert bare.describe(instance, shot["id"], "the rack, cables out")["description"] == (
        "the rack, cables out"
    )
    assert bare.get(instance, shot["id"])[0]["description"] == "the rack, cables out"


def test_a_replacement_that_is_the_same_picture_is_refused(pictures: Any) -> None:
    instance, records = pictures
    shot = records.add(instance, PNG, "screenshot", "the rack", "added by hand")
    with pytest.raises(SetupError, match="the same picture"):
        records.replace(instance, shot["id"], PNG, "again", "added by hand")
    assert records.get(instance, shot["id"])[0]["status"] == "current"


def test_no_notes_bring_no_pictures(pictures: Any) -> None:
    instance, records = pictures
    assert records.for_notes(instance, []) == {}


def test_a_picture_is_not_moved_to_the_kind_it_already_has(pictures: Any) -> None:
    instance, records = pictures
    shot = records.add(instance, PNG, "screenshot", "the rack", "added by hand")
    with pytest.raises(SetupError, match="already screenshot"):
        rekind(records, instance, shot["id"], "screenshot", "same")


def test_a_discarded_picture_can_be_read_but_not_changed(pictures: Any) -> None:
    instance, records = pictures
    shot = records.add(instance, OTHER_PNG, "screenshot", "the cables", "added by hand")
    assert records.discard(instance, shot["id"], "blurred")["status"] == DISCARDED
    with pytest.raises(SetupError, match="is discarded"):
        rekind(records, instance, shot["id"], "reference", "later")


def test_a_picture_the_assistant_never_held_is_not_its_own(pictures: Any) -> None:
    instance, records = pictures
    with pytest.raises(MemoryDenied, match="is not"):
        records.get(instance, "pictures:" + "0" * 64)
