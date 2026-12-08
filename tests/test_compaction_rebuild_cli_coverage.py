"""Rebuild job: its subject lookup, a working lookup, a refusal and unpublished rebuilds."""

import argparse
from pathlib import Path
from typing import Any

import pytest
from test_compaction_rebuild import _job, _nightly
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow
from test_nightly import _config

from anamnema import compaction_rebuild, compaction_rebuild_cli
from anamnema.archive_models import digest
from anamnema.briefing_change import Change
from anamnema.briefing_select import BriefSelector
from anamnema.compaction_rebuild import FAILED, REPLACED, begin, read_record
from anamnema.ingest_config import archive_settings
from anamnema.setup_config import SetupError, load_config
from anamnema.subjects import Resolved


class Graph:
    def close(self) -> None:
        pass


def arguments(path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        finish_config=path,
        session="s1",
        generation="100",
        config=None,
        archive_config=None,
        memory_config=None,
    )


def prepared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config = _nightly(tmp_path, "aurum")
    path = tmp_path / "nightly.json"
    path.write_text(config.model_dump_json(), encoding="utf-8")
    begin(config, "s1", "100")
    changes = {"b1": Change("", 0, 100), "b2": Change("", 0, 100)}
    _job(monkeypatch, Graph, changes, [])
    record = compaction_rebuild.record_path(config.state_directory, "aurum", "s1", "100")
    return config, path, record


def test_a_subject_is_looked_up_in_the_store_through_the_installed_encoder(
    memory_workflow, tmp_path: Path
) -> None:
    instance, _, engine, server, _, _, _, archive = memory_workflow
    options = _cli_options(instance, engine, server, archive, tmp_path)
    paths = dict(zip(options[2::2], options[3::2], strict=True))
    setup = load_config(Path(paths["--config"]))
    config = _config(tmp_path, instance, search_config=Path(paths["--search-config"]))
    resolver = compaction_rebuild_cli.resolver_for(
        setup, archive_settings(Path(paths["--archive-config"])), config, engine.store
    )
    identity = engine.search(instance, "retention")["notes"][0]["id"]
    found = resolver("retention")
    assert found.notes == [identity]
    assert found.selectors
    assert [call[0] for call in server.calls].count("/v1/embeddings") >= 1


def test_a_lookup_that_works_is_recorded_as_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, path, record = prepared(tmp_path, monkeypatch)

    def lookup(*_profiles: Any):
        def found(_subject: str) -> Resolved:
            return Resolved([BriefSelector(kind="note", value="n1")], ["n1"], [])

        return found

    monkeypatch.setattr(compaction_rebuild_cli, "resolver_for", lookup)
    compaction_rebuild_cli.run_rebuild_session(arguments(path))
    assert read_record(record)["resolved"] is True


def test_a_chain_without_a_briefing_stage_fails_the_record_and_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, path, record = prepared(tmp_path, monkeypatch)
    path.write_text(config.model_copy(update={"briefings": None}).model_dump_json())
    no_briefing_args = arguments(path)
    with pytest.raises(SetupError, match="no briefing stage"):
        compaction_rebuild_cli.run_rebuild_session(no_briefing_args)
    stored = read_record(record)
    assert stored["status"] == FAILED
    assert "no briefing stage" in stored["error"]


def test_a_rebuild_that_a_newer_compaction_replaced_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, path, record = prepared(tmp_path, monkeypatch)
    compaction_rebuild.update(record, status=REPLACED, replaced_by="200")
    compaction_rebuild_cli.run_rebuild_session(arguments(path))
    assert read_record(record)["published"] is False
    assert read_record(record)["status"] == REPLACED


def test_a_rebuild_whose_members_are_no_longer_held_publishes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config, path, record = prepared(tmp_path, monkeypatch)
    stack = config.briefings.stack_root / digest(["aurum", "s1"]) / "stack.json"
    stack.unlink()
    compaction_rebuild_cli.run_rebuild_session(arguments(path))
    assert read_record(record)["published"] is False
