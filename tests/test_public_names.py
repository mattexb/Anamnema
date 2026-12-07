"""The gate's public-names check: a private term in a public file stops the gate."""

import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).parent.parent / "tools" / "public_names.py"
spec = importlib.util.spec_from_file_location("public_names", TOOL)
assert spec and spec.loader
public_names = importlib.util.module_from_spec(spec)
spec.loader.exec_module(public_names)


def test_a_term_matches_as_a_whole_word_in_any_case(tmp_path: Path) -> None:
    listed = tmp_path / "names.txt"
    listed.write_text("# private\nAlice Example\nhost-7\n\n", encoding="utf-8")
    found = public_names.pattern(public_names.load_terms(listed))
    texts = [("a.py", "x = 1\n# ALICE EXAMPLE wrote this\nhost-7b and host-7 here\n")]
    assert public_names.findings(found, texts) == ["a.py:2: ALICE EXAMPLE", "a.py:3: host-7"]


def test_an_empty_list_opts_out_and_a_missing_one_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    assert public_names.findings(public_names.pattern(public_names.load_terms(empty)), []) == []
    monkeypatch.setenv(public_names.LIST_VARIABLE, str(tmp_path / "absent.txt"))
    with pytest.raises(FileNotFoundError, match="opts out"):
        public_names.load_terms(public_names.list_path())


def test_binary_and_missing_files_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "t.txt").write_text("text", encoding="utf-8")
    (tmp_path / "b.bin").write_bytes(b"\xff\xfe\x00")
    assert public_names.readable(tmp_path, ["t.txt", "b.bin", "gone.txt"]) == [("t.txt", "text")]
