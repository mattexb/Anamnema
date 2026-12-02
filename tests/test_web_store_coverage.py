"""Web storing: a store failure ends the run and keeps the file; a merged repeat has no note."""

import uuid
from pathlib import Path
from typing import Any

import pytest
from search_fixtures import SearchHTTP
from test_web_store import POLICY, fact, facts_file

from anamnema.archive_mongo import MongoArchive
from anamnema.ingest_config import archive_settings
from anamnema.memory_models import MemoryNote, Rewrite
from anamnema.repeat_merge import MergeResult
from anamnema.search_services import CPUEncoder, LocalJSON, load_search_services
from anamnema.setup_config import Endpoint, SetupError
from anamnema.web_store import WebRepeatMerger, WebServices, WebStorer


class Unavailable(CPUEncoder):
    """An encoder service that is down."""

    def __init__(self) -> None:
        pass

    def embed_note(self, text: str) -> Rewrite:
        raise SetupError("encoder unavailable")


class MergesEverything(WebRepeatMerger):
    """A merge that finds every new note to be a repeat of one already held."""

    def __init__(self, store: Any) -> None:
        self.store = store

    def plan(self, notes: list[MemoryNote]) -> MergeResult:
        return MergeResult([])


@pytest.fixture
def archive(disposable_mongo: Any) -> MongoArchive:
    _, client = disposable_mongo
    return MongoArchive(client["web_" + uuid.uuid4().hex], archive_settings())


def test_a_failing_store_service_ends_the_run_and_the_file_waits(
    graph: Any, archive: MongoArchive, tmp_path: Path
) -> None:
    storer = WebStorer(
        WebServices(graph, archive, Unavailable()),
        POLICY,
        "web-" + uuid.uuid4().hex,
        tmp_path / "facts",
    )
    path = facts_file(tmp_path, "c1", [fact("Tea is a drink.")])
    with pytest.raises(SetupError, match="encoder unavailable"):
        storer.run(1)
    assert path.is_file()
    assert not list(path.parent.glob("*.error"))


def test_a_note_the_merge_does_not_keep_is_not_placed_and_the_file_is_stored(
    graph: Any, archive: MongoArchive, tmp_path: Path
) -> None:
    with SearchHTTP() as server:
        policy = load_search_services().model_copy(update={"dimensions": 4})
        connection = LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            policy,
            "fixture-search-token",
            policy.timeout_seconds,
        )
        instance = "web-" + uuid.uuid4().hex
        services = WebServices(graph, archive, CPUEncoder(connection), MergesEverything(graph))
        storer = WebStorer(services, POLICY, instance, tmp_path / "facts")
        path = facts_file(tmp_path, "c1", [fact("Tea is a drink.")])
        result = storer.run(1)
    assert (result["files"], result["notes"]) == (1, 0)
    assert not path.exists()
    assert (
        graph.read(
            f"MATCH (n:{graph.settings.note_label} {{instance:$instance}}) RETURN n.note_id AS id",
            instance=instance,
        )
        == []
    )


def test_a_facts_file_without_facts_is_stored_and_writes_nothing(
    graph: Any, archive: MongoArchive, tmp_path: Path
) -> None:
    with SearchHTTP() as server:
        policy = load_search_services().model_copy(update={"dimensions": 4})
        connection = LocalJSON(
            Endpoint(host="127.0.0.1", port=server.server.server_port),
            policy,
            "fixture-search-token",
            policy.timeout_seconds,
        )
        storer = WebStorer(
            WebServices(graph, archive, CPUEncoder(connection)),
            POLICY,
            "web-" + uuid.uuid4().hex,
            tmp_path / "facts",
        )
        path = facts_file(tmp_path, "empty", [])
        result = storer.run(1)
    assert (result["files"], result["notes"]) == (1, 0)
    assert not path.exists()
