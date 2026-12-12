"""Proposal visibility when a lesson judgement reaches the prompt budget."""

from test_lesson_pages import NOTES, lesson, writer

from anamnema.concepts import UNCONFIRMED, Concept


def test_live_proposals_over_the_budget_fall_back_to_the_ones_named() -> None:
    live = [
        Concept(
            id=f"proposal-{i:03d}",
            definition="An activity. " * 40,
            aliases=(),
            status=UNCONFIRMED,
        )
        for i in range(60)
    ]
    shown = [{**lesson(0), "concepts": ["proposal-007"]}, {**lesson(1), "concepts": None}]
    notes = [{**NOTES[0], "text": "A note about proposal-042."}]
    whole = writer(10**7)._rendered(notes, shown, live)[1]
    small = writer(len(whole.encode()) - 1)
    offered, prompt = small._rendered(notes, shown, live)
    proposed = sorted(name for name in offered if name.startswith("proposal-"))
    assert proposed == ["proposal-007", "proposal-042"]
    assert len(prompt.encode()) < len(whole.encode())
    assert sorted(
        n for n in writer(10**7)._rendered(notes, shown, live)[0] if n.startswith("proposal-")
    ) == [c.id for c in live]
