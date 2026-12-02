"""A cut mark too long for the room left is refused, not truncated into nonsense."""

import pytest

from anamnema.setup_config import SetupError
from anamnema.snapshot_excerpt import cut_mark, fit_entry


def test_an_entry_over_its_ceiling_is_cut_on_a_character_boundary_with_the_mark() -> None:
    mark = " [{left} bytes cut]"
    cut = fit_entry("é" * 40, 60, mark)
    assert len(cut.encode("utf-8")) <= 60
    assert cut.endswith("bytes cut]")
    assert fit_entry("short", 60, mark) == "short"


def test_a_mark_longer_than_the_whole_ceiling_cannot_fit() -> None:
    with pytest.raises(SetupError, match="does not fit under max_dialogue_bytes"):
        fit_entry("x" * 100, 5, " [{left} bytes of the entry were cut]")


def test_a_mark_without_the_left_field_or_unfittable_is_refused() -> None:
    assert cut_mark("[{left}]", 64) == "[{left}]"
    with pytest.raises(SetupError, match="requires exactly the left field"):
        cut_mark("[cut]", 64)
    with pytest.raises(SetupError, match="does not fit under max_dialogue_bytes"):
        cut_mark("[{left} bytes of the entry were cut]", 10)
    with pytest.raises(SetupError, match="not a usable format"):
        cut_mark("[{left!z}]", 64)
