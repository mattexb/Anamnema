"""A rule's exception lives on one entity's card and comes beside the rule only for that entity."""

import pytest
from test_action_hook import _lesson
from test_action_lessons import Encoder, save
from test_graph import note
from test_lesson_graph import lessons as lessons

from anamnema.action_hook import OMITTED, action_hook_policy, render, rendered
from anamnema.action_lessons import ActionLessons
from anamnema.card_graph import CardGraph
from anamnema.card_operations import EntityRequest, entity_operation
from anamnema.card_policy import card_policy
from anamnema.graph_store import MemoryDenied
from anamnema.lesson_policy import lesson_policy

RULE = "lesson-restart"
EXCEPTION = "bench-a is safe to restart remotely by design."


@pytest.fixture
def benches(lessons):
    """One rule, two machines, and a note on the first machine's card linked as its exception."""
    owner, graph = lessons
    save(owner, graph, RULE)
    cards = CardGraph(graph.store, card_policy())
    for name in ("bench-a", "bench-b"):
        cards.create(owner, name, "machine", "Synthetic test machine")
    graph.store.put(owner, (note(owner, "note-safe", text=EXCEPTION, kind="fact"),))
    entity_operation(
        cards,
        owner,
        EntityRequest(
            operation="link",
            name="bench-a",
            note="note-safe",
            reason="Owner said this machine is safe to restart",
            exception_to=RULE,
        ),
    )
    return owner, graph, cards


def _delivered(owner, graph, machine):
    return ActionLessons(graph.store, Encoder(), lesson_policy()).fitting(
        owner, f"Bash\ncommand: purge retention then restart {machine}"
    )["lessons"]


def test_same_rule_two_machines_exception_only_beside_its_own(benches):
    owner, graph, _ = benches
    with_exception = _delivered(owner, graph, "bench-a")
    unchanged = _delivered(owner, graph, "bench-b")
    assert [item["id"] for item in with_exception] == [RULE]
    assert with_exception[0]["exceptions"] == [
        {"entity": "bench-a", "note": "note-safe", "text": EXCEPTION}
    ]
    assert [item["id"] for item in unchanged] == [RULE]
    assert "exceptions" not in unchanged[0]
    assert {k: v for k, v in with_exception[0].items() if k != "exceptions"} == unchanged[0]
    shown = render({"lessons": with_exception}, action_hook_policy())
    assert f"  - EXCEPTION on the card of bench-a: {EXCEPTION} [note-safe]" in shown
    plain = render({"lessons": unchanged}, action_hook_policy())
    assert "EXCEPTION on the card" not in plain
    assert plain == shown.replace(
        f"\n  - EXCEPTION on the card of bench-a: {EXCEPTION} [note-safe]", ""
    )


def test_exception_lives_on_the_card_link(benches):
    owner, _, cards = benches
    assert [n["id"] for n in cards.inputs(owner, "bench-a").notes] == ["note-safe"]
    assert cards.inputs(owner, "bench-b").notes == []


def test_exception_needs_an_own_current_lesson_and_a_link(benches):
    owner, _, cards = benches
    with pytest.raises(MemoryDenied, match="current lesson"):
        cards.link(owner, "bench-b", "note-safe", "No such rule", exception_to="lesson-absent")
    with pytest.raises(MemoryDenied, match="current lesson"):
        cards.link("someone-else", "bench-b", "note-safe", "Foreign", exception_to=RULE)
    with pytest.raises(ValueError, match="only a link"):
        EntityRequest(
            operation="pin", name="bench-a", note="note-safe", reason="x", exception_to=RULE
        )


def test_a_wrong_exception_note_stops_coming(benches):
    owner, graph, _ = benches
    graph.store.write(
        lambda tx: tx.run(
            f"MATCH (n:{graph.store.settings.note_label} {{instance:$o,note_id:'note-safe'}}) "
            "SET n.wrong_open=true",
            o=owner,
        )
    )
    assert "exceptions" not in _delivered(owner, graph, "bench-a")[0]


def test_two_exception_notes_on_one_machine_both_come(benches):
    owner, graph, cards = benches
    second = "bench-a restarts are also logged by its own watchdog."
    graph.store.put(owner, (note(owner, "note-watchdog", text=second, kind="fact"),))
    cards.link(owner, "bench-a", "note-watchdog", "Second exception", exception_to=RULE)
    told = _delivered(owner, graph, "bench-a")[0]["exceptions"]
    assert [item["note"] for item in told] == ["note-safe", "note-watchdog"]


def test_a_shared_alias_names_neither_machine_so_no_override_comes(benches):
    owner, graph, _ = benches
    graph.store.write(
        lambda tx: tx.run(
            f"MATCH (e:{graph.store.settings.entity_label} {{instance:$o}}) "
            "WHERE e.name IN ['bench-a','bench-b'] SET e.aliases=['testrig']",
            o=owner,
        )
    )
    assert "exceptions" not in _delivered(owner, graph, "testrig")[0]
    assert "exceptions" not in _delivered(owner, graph, "bench-b testrig")[0]
    told = _delivered(owner, graph, "bench-a testrig")[0]["exceptions"]
    assert [item["entity"] for item in told] == ["bench-a"]


def test_an_oversized_lesson_is_left_out_said_and_the_rest_still_come():
    policy = action_hook_policy().model_copy(update={"max_context_bytes": 900})
    huge = _lesson("lesson-huge", "word " * 30)
    huge["exceptions"] = [
        {"entity": f"machine-{i}", "note": f"note-{i}", "text": "long " * 40} for i in range(9)
    ]
    context, shown = rendered({"lessons": [huge, _lesson("lesson-after", "small")]}, policy)
    assert len(context.encode("utf-8")) <= 900
    assert shown == ["lesson-after"]
    assert context.endswith(OMITTED.format(1))


def _mixed():
    return {
        "always": [_lesson(f"rule-{i}", "abc " * 45) for i in range(10)],
        "lessons": [_lesson(f"near-{i}", "abc " * 45) for i in range(10)],
    }


def test_one_budget_for_rules_and_lessons_together_rules_first():
    policy = action_hook_policy().model_copy(update={"max_context_bytes": 900})
    context, shown = rendered(_mixed(), policy)
    assert len(context.encode("utf-8")) <= 900
    assert shown and all(identity.startswith("rule-") for identity in shown)
    assert all(f"[{identity}]" in context for identity in shown)
    assert context.count("\n- [lesson") == len(shown)
    assert context.endswith(OMITTED.format(20 - len(shown)))


def test_everything_that_fits_exactly_comes_unchanged_one_byte_less_says_so():
    whole, all_shown = rendered(_mixed(), action_hook_policy())
    size = len(whole.encode("utf-8"))
    exact = action_hook_policy().model_copy(update={"max_context_bytes": size})
    assert rendered(_mixed(), exact) == (whole, all_shown)
    assert len(all_shown) == 20
    short = action_hook_policy().model_copy(update={"max_context_bytes": size - 1})
    context, shown = rendered(_mixed(), short)
    assert len(context.encode("utf-8")) <= size - 1
    assert context.endswith(OMITTED.format(20 - len(shown)))
    assert all(f"[{identity}]" in context for identity in shown)
    one = {"lessons": [_lesson("only", "small")]}
    fit = len(rendered(one, action_hook_policy())[0].encode("utf-8"))
    exact_one = action_hook_policy().model_copy(update={"max_context_bytes": fit})
    assert rendered(one, exact_one)[1] == ["only"]


def test_a_budget_smaller_than_the_notice_brings_nothing():
    tiny = action_hook_policy().model_copy(update={"max_context_bytes": 1})
    assert rendered(_mixed(), tiny) == ("", [])
    notice = len(OMITTED.format(20).encode("utf-8"))
    just = action_hook_policy().model_copy(update={"max_context_bytes": notice})
    assert rendered(_mixed(), just) == (OMITTED.format(20), [])


def test_the_last_lesson_taken_gives_way_for_the_notice():
    pair = {"lessons": [_lesson("first", "word " * 30), _lesson("second", "word " * 30)]}
    first = len(rendered({"lessons": pair["lessons"][:1]}, action_hook_policy())[0].encode())
    room = action_hook_policy().model_copy(update={"max_context_bytes": first})
    assert rendered(pair, room) == (OMITTED.format(2), [])
