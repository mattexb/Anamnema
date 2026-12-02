"""The turn-end review page: nothing fired, and more proposals than the page holds."""

from pathlib import Path
from typing import Any

from anamnema.concept_review import review_page


def proposal(name: str, **changes: Any) -> dict[str, Any]:
    return {"name": name, "definition": f"what {name} is", **changes}


def test_no_proposal_fired_means_no_review(tmp_path: Path) -> None:
    page = tmp_path / "review" / "page.md"
    assert review_page((), [proposal("write-code")], 5, page) == (None, {})
    assert not page.exists()


def test_a_limit_that_shows_nothing_means_no_review(tmp_path: Path) -> None:
    page = tmp_path / "page.md"
    assert review_page(("write-code",), [proposal("write-code")], 0, page) == (None, {})


def test_proposals_beyond_the_limit_are_counted_on_the_page(tmp_path: Path) -> None:
    page = tmp_path / "review" / "page.md"
    unconfirmed = [proposal("write-code", fired_action="edit a.py"), proposal("a"), proposal("b")]
    line, owed = review_page(("write-code",), unconfirmed, 2, page)
    assert line is not None
    assert "1 unconfirmed activity concept(s) fired; review 2 of 3" in line
    assert list(owed) == ["write-code"]
    text = page.read_text(encoding="utf-8")
    assert "## write-code (FIRED)" in text
    assert "## a (not fired yet)" in text
    assert "## b" not in text
    assert "1 more wait for the next review." in text
    assert page.parent.stat().st_mode & 0o777 == 0o700
