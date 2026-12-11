"""A fact, failure or principle by hand."""

import json
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast

import pytest
from search_fixtures import SearchHTTP
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.archive_mongo import MongoArchive
from anamnema.card_graph import CardGraph
from anamnema.card_policy import card_policy
from anamnema.cli import main
from anamnema.ingest_config import archive_settings
from anamnema.lesson_cli import place_notes
from anamnema.lesson_policy import lesson_policy
from anamnema.manual_memory import Entry, remember
from anamnema.memory_sources import SourceLookup
from anamnema.search_services import CPUEncoder, LocalJSON, load_search_services
from anamnema.setup_config import Endpoint, SetupError
from anamnema.source_display import SourceDisplay
from anamnema.source_policy import source_policy
from anamnema.speech_policy import speech_policy
from anamnema.substrates.claude_speech import ClaudeSpeechReader
from anamnema.window_store import WindowStore


@pytest.fixture
def manual(graph: Any, disposable_mongo: Any) -> Iterator[tuple[str, Any, tuple[Any, ...]]]:
    _, client = disposable_mongo
    instance = "manual-" + uuid.uuid4().hex
    archive = MongoArchive(client["manual_" + uuid.uuid4().hex], archive_settings())
    speech = speech_policy()
    display = SourceDisplay(WindowStore(archive, source_policy()), ClaudeSpeechReader(speech))
    sources = SourceLookup(
        archive, graph.settings.max_items, graph.settings.max_source_bytes, display
    )
    with SearchHTTP() as server:
        policy = load_search_services().model_copy(update={"dimensions": 4})
        connection = LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            policy,
            "fixture-search-token",
            policy.timeout_seconds,
        )
        yield instance, graph, (graph, archive, sources, CPUEncoder(connection))


def test_a_remembered_fact_rests_on_its_own_original_and_takes_its_facets(manual: Any) -> None:
    instance, graph, services = manual
    entry = Entry("fact", "The NAS srv-nas-007 is at 192.0.2.50 now.", "matteo")
    result = remember(services, speech_policy(), instance, entry)
    note = graph.note(instance, result["note"])
    assert note["kind"] == "fact"
    assert note["substrate"] == "manual"
    assert note.get("window") is None
    assert note["source_ids"] == [result["manual_entry"]]
    assert {"ip:192.0.2.50", "name:srv-nas-007"} <= set(result["facets"])
    opened = services[2].open_note(graph, instance, result["note"])
    assert opened["rows"] == [
        {"speaker": "matteo", "at": opened["rows"][0]["at"], "text": entry.text, "cited": True}
    ]
    assert opened["judge_against"] == [result["manual_entry"]]


def test_a_remembered_fact_joins_the_named_card_by_hand(manual: Any) -> None:
    instance, graph, services = manual
    cards = CardGraph(graph, card_policy())
    cards.create(instance, "Office NAS", "machine", "fixture machine")
    entry = Entry("fact", "The office NAS has four disks.", "matteo", entities=("office nas",))
    result = remember(services, speech_policy(), instance, entry)
    assert result["cards"] == [
        {"entity": "Office NAS", "linked": True, "rebuilt": False, "why": "no card model"}
    ]
    linked = graph.read(
        f"MATCH (n:{graph.settings.note_label} {{note_id:$note}})-[r:ABOUT_ENTITY]->(e) "
        "RETURN e.name AS name, r.settled AS settled",
        note=result["note"],
    )
    assert linked == [{"name": "Office NAS", "settled": True}]


def test_a_bad_entry_is_refused_before_anything_is_written(manual: Any) -> None:
    instance, graph, services = manual
    speech_rules = speech_policy()
    unknown_kind_entry = Entry("opinion", "No.", "owner")
    with pytest.raises(SetupError, match="one of fact, failure, principle, rule"):
        remember(services, speech_rules, instance, unknown_kind_entry)
    speech_rules = speech_policy()
    unknown_entity_entry = Entry("fact", "X.", "m", entities=("Nobody",))
    with pytest.raises(SetupError, match="fits 0 entities"):
        remember(services, speech_rules, instance, unknown_entity_entry)
    speech_rules = speech_policy()
    blank_text_entry = Entry("fact", "   ", "matteo")
    with pytest.raises(SetupError, match="needs its text"):
        remember(services, speech_rules, instance, blank_text_entry)
    assert (
        graph.read(
            f"MATCH (n:{graph.settings.note_label} {{instance:$instance}}) RETURN n.note_id AS id",
            instance=instance,
        )
        == []
    )


def test_an_event_time_and_a_project_are_kept_and_any_live_entity_is_taken(manual: Any) -> None:
    """--event-time and --project; an unconfirmed entity is live."""
    from anamnema.entity_link_graph import EntityLinkGraph
    from anamnema.entity_link_policy import entity_link_policy
    from anamnema.entity_link_writer import EntityProposal

    instance, graph, services = manual
    EntityLinkGraph(graph, entity_link_policy()).propose(
        instance, (EntityProposal(name="Lab Printer", type="machine"),)
    )
    entry = Entry(
        "failure",
        "The deploy broke the lab printer queue.",
        "matteo",
        entities=("Lab Printer",),
        event_time="2026-11-27T18:00:00+01:00",
        project="Anamnema",
    )
    result = remember(services, speech_policy(), instance, entry)
    note = graph.note(instance, result["note"])
    assert note["event_time"].startswith("2026-11-27T18:00:00")
    assert "project:anamnema" in result["facets"]
    assert result["cards"][0]["entity"] == "Lab Printer"
    speech_rules = speech_policy()
    naive_time_entry = Entry("fact", "X.", "m", event_time="2026-11-27")
    with pytest.raises(SetupError, match="time zone"):
        remember(services, speech_rules, instance, naive_time_entry)


class _Builder:
    """A lesson writer stand-in: records the notes it is given, or refuses like a model error."""

    def __init__(self, fail: bool = False) -> None:
        self.fail, self.calls = fail, list[tuple[str, ...]]()
        self.writer = SimpleNamespace(policy=lesson_policy())

    def build(self, _instance: str, notes: tuple[str, ...], rejudge: bool = False) -> Any:
        self.calls.append(notes)
        if self.fail:
            raise SetupError("lesson model unreachable")
        return {"status": "success", "lessons": [{"id": "l1"}], "unresolved": []}


def test_a_remembered_failure_is_placed_in_a_lesson_at_once(manual: Any) -> None:
    """a hand-written failure or principle joins a lesson right away."""
    instance, graph, services = manual
    entry = Entry("failure", "A gate run in the foreground blocked the session.", "owner")
    note = str(remember(services, speech_policy(), instance, entry)["note"])
    builder = _Builder()
    placed = place_notes(cast(Any, builder), graph, instance, (note,))
    assert builder.calls == [(note,)]
    assert placed == {"notes": 1, "placed": True, "lessons": 1, "unresolved": 0}


def test_a_lesson_step_that_cannot_run_keeps_the_note_and_says_why(manual: Any) -> None:
    instance, graph, _ = manual
    refused = place_notes(cast(Any, _Builder(fail=True)), graph, instance, ("n1",))
    assert refused == {"notes": 1, "placed": False, "reason": "lesson model unreachable"}
    assert place_notes(None, graph, instance, ("n1",)) == {
        "notes": 1,
        "placed": False,
        "reason": "no lesson model given",
    }


def test_remember_takes_the_lesson_model_file() -> None:
    from anamnema.cli import _parser

    argv = ["remember", "--instance", "a", "--kind", "failure", "--text", "x"]
    args = _parser().parse_args([*argv, "--lesson-model-file", "/m"])
    assert str(args.lesson_model_file) == "/m"


def test_a_bad_lesson_model_file_refuses_remember_before_anything_is_written(
    memory_workflow: Any, tmp_path: Any, capsys: Any
) -> None:
    """A model file is refused before anything is sent, so nothing is stored and the same
    entry sent without it makes one note; its lesson placement is left to the chain."""
    instance, _original, engine, server, _, _, _, archive = memory_workflow
    options = _cli_options(instance, engine, server, archive, tmp_path, typed=True)
    missing = tmp_path / "no-such-model.json"
    argv = ["remember", "--kind", "failure", "--text", "A gate ran in the foreground."]
    assert main([*argv, "--lesson-model-file", str(missing), *options]) == 2
    capsys.readouterr()
    rows = engine.store.read(
        f"MATCH (n:{engine.store.settings.note_label} {{instance:$instance}}) "
        "WHERE n.kind = 'failure' RETURN count(n) AS notes",
        instance=instance,
    )
    assert rows[0]["notes"] == 0
    manual = archive.database[archive.settings.collections["conversation"]].count_documents(
        {"instance": instance, "substrate": "manual"}
    )
    assert manual == 0
    # The same entry without the bad file is stored once: the counts above can see one.
    assert main([*argv, *options]) == 0
    assert json.loads(capsys.readouterr().out)["lesson_step"] == {
        "notes": 1,
        "placed": False,
        "reason": "left to the finishing chain",
    }
    assert (
        engine.store.read(
            f"MATCH (n:{engine.store.settings.note_label} {{instance:$instance}}) "
            "WHERE n.kind = 'failure' RETURN count(n) AS notes",
            instance=instance,
        )[0]["notes"]
        == 1
    )
    assert (
        archive.database[archive.settings.collections["conversation"]].count_documents(
            {"instance": instance, "substrate": "manual"}
        )
        == 1
    )
