"""The critical identity entries and their boot file."""

import argparse
import threading
import uuid
from pathlib import Path
from typing import Any

import pytest
from service_fixtures import remote

from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.continuity import Continuity
from anamnema.continuity_config import ContinuityConfig, continuity_policy
from anamnema.continuity_state import StateFiles
from anamnema.identity_boot import BootFileError, boot_text, export_boot, read_boot
from anamnema.setup_config import SetupError


def _row(n: int) -> dict[str, Any]:
    return {
        "uuid": f"u{n}",
        "entity": "assistant_identity",
        "entity_type": "person",
        "content": f"truth {n} — è",
        "created_at": f"2026-11-0{n} 10:00:00",
    }


def _reader(revision: str, rows: list[dict[str, Any]]) -> Any:
    return lambda: {"revision": revision, "rows": rows}


def test_a_newer_revision_replaces_the_file_and_keeps_the_last_good_one(tmp_path: Path) -> None:
    path = tmp_path / "identity" / "critical.jsonl"
    assert export_boot(_reader("r1", [_row(1)]), path, "a")["written"]
    assert export_boot(_reader("r2", [_row(1), _row(2)]), path, "a")["count"] == 2
    header, rows = read_boot(path)
    assert header["revision"] == "r2"
    assert [r["uuid"] for r in rows] == ["u1", "u2"]
    assert read_boot(path.with_name("critical.jsonl.prev"))[0]["revision"] == "r1"
    assert export_boot(_reader("r2", [_row(1), _row(2)]), path, "a")["reason"] == "unchanged"


def test_an_older_exporter_never_replaces_a_newer_file(tmp_path: Path) -> None:
    path = tmp_path / "critical.jsonl"
    export_boot(_reader("r5", [_row(1)]), path, "a")
    assert export_boot(_reader("r4", []), path, "a")["reason"] == "older than the file"
    assert read_boot(path)[0]["revision"] == "r5"


def test_concurrent_exports_are_serialized_and_the_newest_wins(tmp_path: Path) -> None:
    path = tmp_path / "critical.jsonl"
    revisions = [f"r{n:02d}" for n in range(12)]
    threads = [
        threading.Thread(target=export_boot, args=(_reader(r, [_row(1)]), path, "a"))
        for r in reversed(revisions)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert read_boot(path)[0]["revision"] == revisions[-1]


def test_a_failed_export_marks_the_file_stale_and_the_retry_clears_it(tmp_path: Path) -> None:
    path = tmp_path / "critical.jsonl"
    export_boot(_reader("r1", [_row(1)]), path, "a")

    def store_down() -> dict[str, Any]:
        raise ConnectionError("graph unreachable after the write")

    with pytest.raises(ConnectionError):
        export_boot(store_down, path, "a")
    assert boot_text(path).startswith("boot snapshot stale:")
    assert export_boot(_reader("r1", [_row(1)]), path, "a")["written"]
    assert not boot_text(path).startswith("boot snapshot stale:")


@pytest.mark.parametrize("damage", ["truncate", "edit", "garbage", "empty"])
def test_a_damaged_file_falls_back_to_the_last_good_one(tmp_path: Path, damage: str) -> None:
    path = tmp_path / "critical.jsonl"
    export_boot(_reader("r1", [_row(1)]), path, "a")
    export_boot(_reader("r2", [_row(1), _row(2)]), path, "a")
    text = path.read_text(encoding="utf-8")
    broken = {
        "truncate": text[: len(text) // 2],
        "edit": text.replace("truth 2", "truth X"),
        "garbage": "not json\n",
        "empty": "",
    }[damage]
    path.write_text(broken, encoding="utf-8")
    with pytest.raises(BootFileError):
        read_boot(path)
    shown = boot_text(path)
    assert "using the previous good file" in shown
    assert "truth 1" in shown
    assert "truth 2" not in shown


def test_session_start_reads_the_boot_file_or_its_last_good_copy(tmp_path: Path) -> None:
    path = tmp_path / "critical.jsonl"
    export_boot(_reader("r1", [_row(1)]), path, "a")
    export_boot(_reader("r2", [_row(1), _row(2)]), path, "a")
    path.write_text("not json\n", encoding="utf-8")
    config = ContinuityConfig(instance="a", state_root=tmp_path / "managed", identity_files=(path,))
    core = Continuity(config, continuity_policy())
    core.start("session-one", "startup")
    files = StateFiles(core.config, core.policy, "session-one")
    with files.locked() as held:
        data = files.content(held.reads[0].blob)
    assert "using the previous good file" in data
    assert "truth 1" in data


def _args(file: Path, action: str, **given: Any) -> argparse.Namespace:
    fields = {"entity": None, "text": None, "entry": None, "reason": None}
    return argparse.Namespace(
        command="identity",
        instance=given.pop("instance"),
        action=action,
        file=file,
        **{**fields, **given},
    )


def run_identity(args: argparse.Namespace, graph: Any) -> dict[str, Any]:
    """``anamnema identity`` as the command line runs it: through the service."""
    return remote(graph, args)


def test_add_and_drop_rewrite_the_boot_file_at_once(graph: Any, tmp_path: Path) -> None:
    owner = "identity-" + uuid.uuid4().hex
    CardGraph(graph, card_policy()).create(owner, "Assistant", "person", "fixture")
    path = tmp_path / "critical.jsonl"
    added = run_identity(
        _args(path, "add", instance=owner, entity="Assistant", text="I check first."), graph
    )
    entry = added["change"]["added"]
    assert added["boot_file"]["written"]
    assert [r["uuid"] for r in read_boot(path)[1]] == [entry]
    duplicate_add_args = _args(
        path, "add", instance=owner, entity="Assistant", text="I check first."
    )
    with pytest.raises(SetupError, match="HTTP 409"):
        run_identity(duplicate_add_args, graph)
    unknown_entity_args = _args(path, "add", instance=owner, entity="Nobody", text="x")
    with pytest.raises(SetupError, match="HTTP 403"):
        run_identity(unknown_entity_args, graph)
    dropped = run_identity(
        _args(path, "drop", instance=owner, entry=entry, reason="no longer true"), graph
    )
    assert dropped["boot_file"]["written"]
    assert read_boot(path)[1] == []
    assert (
        run_identity(_args(path, "export", instance=owner), graph)["boot_file"]["reason"]
        == "unchanged"
    )
    relative_export_args = _args(Path("relative.jsonl"), "export", instance=owner)
    with pytest.raises(SetupError, match="absolute"):
        run_identity(relative_export_args, graph)


def test_the_boot_file_follows_a_drop_and_a_rename_of_its_entities(
    graph: Any, tmp_path: Path
) -> None:
    """A dropped entity's entries leave, a renamed one's carry the new name."""
    from anamnema.card_growth_store import GrowthStore

    owner = "identity-" + uuid.uuid4().hex
    cards = CardGraph(graph, card_policy())
    cards.create(owner, "Andie", "person", "fixture")
    cards.create(owner, "Old Desk", "place", "fixture")
    path = tmp_path / "critical.jsonl"
    run_identity(_args(path, "add", instance=owner, entity="Andie", text="My friend."), graph)
    run_identity(_args(path, "add", instance=owner, entity="Old Desk", text="Where I sit."), graph)
    cards.decide(owner, "Old Desk", "drop", "moved out")
    GrowthStore(graph).rename(owner, "Andie", "Andie Camden")
    written = run_identity(_args(path, "export", instance=owner), graph)
    assert written["boot_file"]["written"]
    assert [(r["entity"], r["content"]) for r in read_boot(path)[1]] == [
        ("Andie Camden", "My friend.")
    ]
