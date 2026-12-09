"""First mention brings the card, once per context window."""

import io
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from test_graph import note

from anamnema import recall_hook
from anamnema.action_hook import action_hook_policy, run_action
from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.hook_session import SessionState, load_session, save_session, state_path
from anamnema.memory_engine import MemoryEngine
from anamnema.memory_service import MentionsRequest, mentions
from anamnema.mention_cards import CARD_FOOTER, CardWindow, mention_cards, mentioned
from anamnema.recall_hook import RecallDeployment, recall_policy, run_recall
from anamnema.window_hook import run_window, window_hook_policy

ROSTER = [
    {"name": "Andie Camden", "type": "person", "aliases": ["Andie", "Camden"]},
    {"name": "Saro Sgarlo", "type": "person", "aliases": ["Saro", "Camden"]},
    {"name": "Elian Naima", "type": "person", "aliases": ["Elian"]},
    {"name": "Proposed", "type": "machine", "aliases": [], "status": "unconfirmed"},
]
CARDS: dict[str, list[dict[str, Any]]] = {
    "Andie Camden": [
        {"text": "Runs Ragnar.", "notes": ["n1", "n2", "n3", "n4"], "front": True},
        {"text": "Has a studio.", "notes": ["n6"], "front": False},
    ],
    "Elian Naima": [{"text": "Codex sister.", "notes": ["n5"], "front": True}],
    "Saro Sgarlo": [],
}


def _cards(read: list[str]) -> Any:
    def card_of(name: str) -> list[dict[str, Any]] | None:
        read.append(name)
        return CARDS.get(name, [])

    return card_of


def test_names_are_whole_words_and_proposed_never_come() -> None:
    sure, shared = mentioned("Andie.db, AndreaHome and the Proposed node", ROSTER)
    assert sure == []
    assert shared == {}
    sure, shared = mentioned("ask andie, then send ElianBot to Elian", ROSTER)
    assert sure == ["Andie Camden", "Elian Naima"]
    assert shared == {}


def test_a_shared_name_asks_unless_the_text_names_one_of_its_entities() -> None:
    sure, shared = mentioned("Camden called", ROSTER)
    assert sure == []
    assert shared == {"camden": ["Andie Camden", "Saro Sgarlo"]}
    sure, shared = mentioned("Camden called, Andie said so", ROSTER)
    assert sure == ["Andie Camden"]
    assert shared == {}


def test_an_uncarded_type_never_comes_nor_shares_a_name() -> None:
    """The assistant's own entity, say: its identity already holds it."""
    roster = [*ROSTER, {"name": "Assistant", "type": "self", "aliases": ["Camden"]}]
    sure, shared = mentioned("Assistant and Andie", roster)
    assert sure == ["Andie Camden", "Assistant"]
    sure, shared = mentioned("Assistant and Andie", roster, frozenset({"self"}))
    assert sure == ["Andie Camden"]
    assert shared == {}
    sure, shared = mentioned("Camden called", roster, frozenset({"self"}))
    assert shared == {"camden": ["Andie Camden", "Saro Sgarlo"]}


COMMAND_WORDS = [
    {"name": "Proxy pair", "type": "machine", "aliases": ["NPM", "Nginx Proxy Manager"]},
    {"name": "io", "type": "machine", "aliases": []},
    {"name": "Staging VM (removed)", "type": "machine", "aliases": ["VM 900", "2000"]},
    {"name": "Echo", "type": "machine", "aliases": []},
]


@pytest.mark.parametrize(
    "text",
    [
        "npm --prefix site-builder run build",
        "Private atomic IO extracted into private_files.py",
        "1,022 notes, 2000 of them old",
        'echo "done"',
    ],
)
def test_command_words_and_bare_numbers_bring_no_card(text: str) -> None:
    assert mentioned(text, COMMAND_WORDS) == ([], {})


def test_a_card_comes_once_per_window_with_one_footer_and_the_rest_counted() -> None:
    read: list[str] = []
    window = CardWindow([], [], None)
    first = mention_cards(
        "tell Elian and Andie, and Camden too", lambda: ROSTER, _cards(read), window
    )
    assert first is not None
    assert "**Elian Naima** (memory card" in first
    assert "- Codex sister. [n5]" in first
    assert "- Runs Ragnar. [n1, n2, n3]" in first
    assert "Has a studio" not in first
    assert "1 more facts: anamnema card" in first
    assert first.count(CARD_FOOTER) == 1
    again = mention_cards("Elian and Andie again", lambda: ROSTER, _cards(read), window)
    assert again is None
    assert read == ["Andie Camden", "Elian Naima"]
    assert mention_cards("/clear Elian", lambda: ROSTER, _cards(read), CardWindow()) is None


def test_a_room_limits_the_assistants_names_and_none_never_limits() -> None:
    text = "Andie, Elian, Saro Sgarlo"
    once = mention_cards(text, lambda: ROSTER, _cards([]), CardWindow([], [], 1))
    assert once is not None
    assert once.count("memory card") == 1
    assert mention_cards("Saro Sgarlo", lambda: ROSTER, _cards([]), CardWindow([], [], 0)) is None
    every = mention_cards(text, lambda: ROSTER, _cards([]), CardWindow(["x"] * 40, [], None))
    assert every is not None
    assert every.count("memory card") == 2  # Saro's card is empty


def test_a_store_failure_brings_nothing_and_a_pending_card_comes_later() -> None:
    def broken() -> list[dict[str, Any]]:
        raise RuntimeError("store down")

    assert mention_cards("Elian", broken, _cards([]), CardWindow()) is None
    window = CardWindow()
    assert mention_cards("Elian", lambda: ROSTER, lambda _n: None, window) is None
    assert window.brought == []  # pending: not counted, the next mention brings it
    assert mention_cards("Elian", lambda: ROSTER, _cards([]), window) is not None


class Engine(MemoryEngine):
    """The parts of the engine the mentions route reads: the store and the card graph."""

    def __init__(self, store: Any, cards: CardGraph) -> None:
        self.store, self.card_graph = store, cards


def test_the_service_brings_a_built_card_and_not_a_pending_one(graph: Any) -> None:
    owner = "mention-fixture-" + uuid.uuid4().hex
    cards = CardGraph(graph, card_policy())
    cards.create(owner, "Example Host", "machine", "Explicit example entity")
    graph.put(owner, (note(owner),))
    cards.link(owner, "Example Host", "note-one", "Explicit source link")
    engine = Engine(graph, cards)
    pending = mentions(engine, owner, MentionsRequest(text="the Example Host is down"))
    assert pending == {"context": None, "brought": [], "asked": []}
    revision = cards.inputs(owner, "Example Host").entity["revision"]
    line = {"text": "Retention is fourteen days.", "notes": ["note-one"], "front": True}
    cards.commit(owner, "Example Host", revision, [line], "synthetic-writer")
    built = mentions(engine, owner, MentionsRequest(text="the Example Host is down"))
    assert built["brought"] == ["Example Host"]
    assert "- Retention is fourteen days. [note-one]" in str(built["context"])


@pytest.fixture
def bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recall_hook, "service_bearer", lambda _d, _s: "fixture-bearer")


def _deployment(tmp_path: Path) -> RecallDeployment:
    return RecallDeployment(
        instance="aura", cwd=tmp_path, config=tmp_path / "setup.json", state_dir=tmp_path / "s"
    )


def _service(sent: list[dict[str, Any]]) -> Any:
    def ask(url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        if url.endswith("/v1/mentions"):
            sent.append(body)
            known = list(body["brought"])
            new = [n for n in ("Elian Naima",) if n not in known and "Elian" in body["text"]]
            return {
                "context": "**Elian Naima** card" if new else None,
                "brought": known + new,
                "asked": [],
            }
        return {
            "notes": [],
            "lessons": [],
            "always": [],
            "fired": [],
            "advised": [],
            "query_vector": [1.0],
        }

    return ask


def test_a_short_prompt_still_brings_the_card_of_a_name(tmp_path: Path, bearer: None) -> None:
    sent: list[dict[str, Any]] = []
    stream = io.StringIO(
        json.dumps(
            {
                "hook_event_name": "UserPromptSubmit",
                "prompt": "Elian?",
                "cwd": str(tmp_path),
                "session_id": "s1",
            }
        )
    )
    out = run_recall(stream, _deployment(tmp_path), recall_policy(), _service(sent))
    # The session's first message also asks the subject question (feature 12), before the card.
    context = out["hookSpecificOutput"]["additionalContext"]
    assert context.startswith("Memory subject check.")
    assert context.endswith("\n\n**Elian Naima** card")
    assert sent[0]["room"] is None
    assert load_session(tmp_path / "s" / "s1.recall.json").entity_cards == ("Elian Naima",)


def test_an_actions_names_spend_their_own_budget_and_a_read_brings_its_card(
    tmp_path: Path, bearer: None
) -> None:
    sent: list[dict[str, Any]] = []
    policy = action_hook_policy().model_copy(update={"mention_cards_per_window": 1})
    data = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "git log", "description": "Elian's commits"},
        "cwd": str(tmp_path),
        "session_id": "s1",
    }
    out = run_action(io.StringIO(json.dumps(data)), _deployment(tmp_path), policy, _service(sent))
    assert out["hookSpecificOutput"]["additionalContext"] == "**Elian Naima** card"
    assert sent[0]["room"] == 1
    state = load_session(tmp_path / "s" / "s1.recall.json")
    assert state.action_cards == 1
    assert state.entity_cards == ("Elian Naima",)
    run_action(io.StringIO(json.dumps(data)), _deployment(tmp_path), policy, _service(sent))
    assert len(sent) == 1  # the window's own budget is spent: the service is not asked


def test_a_compaction_lets_every_card_come_again(tmp_path: Path) -> None:
    path = state_path(tmp_path / "s", "s1")
    assert path is not None
    save_session(
        path, SessionState(entity_cards=("Elian Naima",), entity_asked=("x",), action_cards=3)
    )
    event = {"session_id": "s1", "cwd": str(tmp_path), "source": "compact"}
    run_window(io.StringIO(json.dumps(event)), _deployment(tmp_path), window_hook_policy())
    state = load_session(path)
    assert state.entity_cards == ()
    assert state.entity_asked == ()
    assert state.action_cards == 0


def test_a_card_comes_with_the_notice_when_the_advice_fails(tmp_path: Path, bearer: None) -> None:
    """A card counted as brought is never lost to a failed advice call."""
    from anamnema.setup_config import SetupError

    def ask(url: str, body: dict[str, Any], _token: str, _policy: Any) -> dict[str, Any]:
        if url.endswith("/v1/mentions"):
            return {"context": "**Elian Naima** card", "brought": ["Elian Naima"], "asked": []}
        raise SetupError("memory service unreachable")

    data = {
        "hook_event_name": "PreToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "make deploy", "description": "Elian's deploy"},
        "cwd": str(tmp_path),
        "session_id": "s1",
    }
    out = run_action(
        io.StringIO(json.dumps(data)), _deployment(tmp_path), action_hook_policy(), ask
    )
    assert out["hookSpecificOutput"]["additionalContext"] == "**Elian Naima** card"
    assert "memory service unreachable" in out["systemMessage"]


def test_each_card_line_names_the_day_of_its_newest_note(graph: Any) -> None:
    """A card line says when what it rests on was told."""

    owner = "mention-date-" + uuid.uuid4().hex
    cards = CardGraph(graph, card_policy())
    cards.create(owner, "Example Host", "machine", "Explicit example entity")
    graph.put(owner, (note(owner, said_at="2026-11-08T09:00:00Z"),))
    cards.link(owner, "Example Host", "note-one", "Explicit source link")
    revision = cards.inputs(owner, "Example Host").entity["revision"]
    line = {"text": "Retention is fourteen days.", "notes": ["note-one"], "front": True}
    cards.commit(owner, "Example Host", revision, [line], "synthetic-writer")
    shown = cards.mention_card(owner, "Example Host")
    assert shown is not None
    assert str(shown[0]["as_of"]).startswith("2026-11-08")
    text = mention_cards(
        "Example Host",
        lambda: [{"name": "Example Host", "aliases": []}],
        lambda _n: shown,
        CardWindow(),
    )
    assert f"(newest note {str(shown[0]['as_of'])[:10]})" in str(text)
