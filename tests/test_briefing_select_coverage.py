"""Briefing selection refuses an unusable owner, selector count or limit, and repeats."""

from typing import Any

import pytest

from anamnema.briefing_select import brief_selector, select_briefing
from anamnema.setup_config import SetupError


def test_a_blank_owner_no_selector_or_no_room_is_refused(graph: Any) -> None:
    one = (brief_selector("note:n1"),)
    for owner, selectors, limit in (("  ", one, 5), ("owner", (), 5), ("owner", one, 0)):
        with pytest.raises(SetupError, match="owner, selector count or note limit is invalid"):
            select_briefing(graph, owner, selectors, limit)
    too_many = tuple(brief_selector(f"note:n{i}") for i in range(graph.settings.max_items + 1))
    with pytest.raises(SetupError, match="owner, selector count or note limit is invalid"):
        select_briefing(graph, "owner", too_many, 5)


def test_the_same_selector_twice_is_refused(graph: Any) -> None:
    twice = (brief_selector("note:n1"), brief_selector("note:n1"))
    with pytest.raises(SetupError, match="selectors repeat"):
        select_briefing(graph, "owner", twice, 5)
