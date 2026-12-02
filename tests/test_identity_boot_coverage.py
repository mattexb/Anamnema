"""Boot file: headers that are not headers, recognition of a good file, export over a bad one."""

import json
from pathlib import Path

import pytest
from test_identity import _reader, _row

from anamnema import identity_boot
from anamnema.identity_boot import BootFileError, export_boot, is_boot_file, read_boot


@pytest.mark.parametrize("first", ["[1, 2]", '{"schema": 2, "count": 0}', '"text"'])
def test_a_first_line_that_is_not_a_schema_one_header_is_refused(tmp_path: Path, first: str):
    path = tmp_path / "critical.jsonl"
    path.write_text(first + "\n", encoding="utf-8")
    with pytest.raises(BootFileError, match="schema is not"):
        read_boot(path)


def test_a_good_file_is_recognised_and_a_foreign_one_is_not(tmp_path: Path):
    path = tmp_path / "critical.jsonl"
    export_boot(_reader("r1", [_row(1)]), path, "a")
    assert is_boot_file(path)
    other = tmp_path / "notes.jsonl"
    other.write_text(json.dumps({"title": "not a boot file"}) + "\n", encoding="utf-8")
    assert not is_boot_file(other)
    assert not is_boot_file(tmp_path / "absent.jsonl")


def test_an_export_replaces_a_damaged_file_without_keeping_it_as_the_last_good_one(
    tmp_path: Path,
):
    path = tmp_path / "critical.jsonl"
    path.write_text("damaged beyond reading\n", encoding="utf-8")
    result = export_boot(_reader("r1", [_row(1)]), path, "a")
    assert result == {"written": True, "revision": "r1", "count": 1}
    assert read_boot(path)[0]["revision"] == "r1"
    assert not path.with_name("critical.jsonl.prev").exists()


def test_a_written_file_that_reads_back_short_is_refused_and_the_last_good_one_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = tmp_path / "critical.jsonl"
    export_boot(_reader("r1", [_row(1)]), path, "a")
    good = path.read_text(encoding="utf-8")
    real_read = identity_boot.read_boot

    def short_read(target: Path) -> tuple[dict[str, object], list[dict[str, object]]]:
        header, rows = real_read(target)
        if target.name.endswith(".tmp"):
            return {**header, "count": 0}, rows
        return header, rows

    monkeypatch.setattr(identity_boot, "read_boot", short_read)
    reader = _reader("r2", [_row(1), _row(2)])
    with pytest.raises(BootFileError, match="count differs from the read"):
        export_boot(reader, path, "a")
    assert path.read_text(encoding="utf-8") == good
