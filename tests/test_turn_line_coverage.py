"""Turn line: unreadable log rows, every rebuild state and a line that names briefings."""

import json
from pathlib import Path

from anamnema.archive_models import digest
from anamnema.delivery_log import logged
from anamnema.delivery_receipt import paint
from anamnema.turn_line import Turn, line, rebuild_marks


def test_the_delivery_log_skips_lines_that_are_not_rows(tmp_path: Path) -> None:
    path = tmp_path / "s1.recall.log"
    path.write_text(
        '{"channel": "prompt"}\nnot json at all\n[1, 2]\n{"channel": "action"}\n',
        encoding="utf-8",
    )
    assert logged(path) == [{"channel": "prompt"}, {"channel": "action"}]
    assert logged(tmp_path / "absent.log") == []


def test_rebuild_marks_tell_each_state_and_skip_unreadable_or_unknown_records(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "rebuilds"
    folder.mkdir()
    prefix = digest(["aura", "s1"])
    (folder / f"{prefix}.1.json").write_text("{broken", encoding="utf-8")
    (folder / f"{prefix}.2.json").write_text(
        json.dumps({"generation": "2", "status": "failed", "members": ["a", "b"]}),
        encoding="utf-8",
    )
    (folder / f"{prefix}.3.json").write_text(
        json.dumps({"generation": "3", "status": "paused"}), encoding="utf-8"
    )
    (folder / f"{prefix}.4.json").write_text(
        json.dumps({"generation": "4", "status": "running", "members": ["a"]}), encoding="utf-8"
    )
    (folder / f"{prefix}.5.json").write_text(
        json.dumps({"generation": "5", "status": "done", "unchanged": ["a", "b"]}),
        encoding="utf-8",
    )
    (folder / f"{prefix}.6.json").write_text("[1]", encoding="utf-8")
    assert rebuild_marks(tmp_path, "aura", "s1") == {
        "rebuild:2:failed": "rebuild failed: 2 briefings kept as before",
        "rebuild:4:running": "1 briefing rebuilding",
        "rebuild:5:done": "rebuild done, 2 kept as they were",
    }
    assert rebuild_marks(None, "aura", "s1") == {}
    assert rebuild_marks(tmp_path / "other", "aura", "s1") == {}


def test_the_line_names_the_briefings_it_sent() -> None:
    assert line(Turn(briefings=("Elian", "Aura"))) == paint("memory: 2 briefings (Elian, Aura)")
