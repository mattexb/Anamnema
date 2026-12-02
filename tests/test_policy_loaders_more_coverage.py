"""Failure paths of the small policy loaders and validators, through their public entry points."""

import base64
import hashlib
import json
import stat
import struct
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_model_runtime import runtime as runtime
from test_ssh_tunnel import tunnel

from anamnema import archive_access, note_clean_graph, web_notes
from anamnema.archive_access import connect
from anamnema.briefing_change import rebuild_policy
from anamnema.card_policy import CardPolicy, card_policy
from anamnema.entity_link_policy import entity_link_policy
from anamnema.ingest_config import archive_settings
from anamnema.lesson_gate import routes_for, system_of
from anamnema.memory_config import MemorySettings, RatingSettings, load_memory
from anamnema.memory_rating import NoteRating, priority
from anamnema.model_runtime import ModelRuntime, model_units
from anamnema.note_clean_graph import clean_policy
from anamnema.retrieval_config import load_retrieval
from anamnema.secret_service import SecretService, secret_policy
from anamnema.setup_answers import save_answers
from anamnema.setup_config import Endpoint, SetupError, load_config
from anamnema.ssh_tunnel import ModelTunnel
from anamnema.usage import plain_line, usage_record


@pytest.mark.parametrize(
    "loader",
    [
        rebuild_policy,
        entity_link_policy,
        load_retrieval,
        card_policy,
        clean_policy,
        secret_policy,
        load_memory,
    ],
)
@pytest.mark.parametrize("content", [None, "{not json", b"\xff\xfe"])
def test_every_policy_loader_names_failures_as_setup_errors(loader, content, tmp_path: Path):
    path = tmp_path / "policy.json"
    if isinstance(content, bytes):
        path.write_bytes(content)
    elif isinstance(content, str):
        path.write_text(content, encoding="utf-8")
    with pytest.raises(SetupError):
        loader(path)


@pytest.mark.parametrize("text", ["{}", "[]", '"notes"'], ids=["no-notes", "list", "string"])
def test_web_notes_policy_failure_is_a_setup_error(monkeypatch: pytest.MonkeyPatch, text: str):
    class Broken:
        def joinpath(self, name: str) -> Broken:
            return self

        def read_text(self, encoding: str) -> str:
            return text

    monkeypatch.setattr(web_notes, "files", lambda package: Broken())
    web_notes.web_notes_policy.cache_clear()
    try:
        with pytest.raises(SetupError, match="invalid web notes policy"):
            web_notes.web_notes_policy()
    finally:
        web_notes.web_notes_policy.cache_clear()


def test_web_header_is_empty_for_a_note_of_another_kind():
    assert web_notes.web_header({"kind": "decision", "url": "https://example.org"}) == {}


def test_note_clean_policy_failure_message_names_the_error_type(tmp_path: Path):
    with pytest.raises(SetupError, match="invalid cleanup policy"):
        clean_policy(tmp_path / "absent.json")
    assert note_clean_graph.clean_policy().max_notes > 0


def test_memory_settings_refuse_a_cap_above_the_floor():
    rating = load_memory().rating.model_dump()
    rating["wrong_cap_margin"] = min(1.0, rating["floor"] + 0.01)
    with pytest.raises(ValidationError, match="exceeds floor"):
        RatingSettings.model_validate(rating)


def test_memory_settings_refuse_duplicate_labels_and_oversized_topics():
    raw = load_memory().model_dump()
    duplicated = {**raw, "piece_label": raw["note_label"]}
    with pytest.raises(ValidationError, match="labels must be distinct"):
        MemorySettings.model_validate(duplicated)
    topics = {**raw["topics"], "candidates": raw["max_items"] + 1}
    with pytest.raises(ValidationError, match="topic candidates"):
        MemorySettings.model_validate({**raw, "topics": topics})


def test_card_policy_refuses_reserved_request_keys():
    raw = card_policy().model_dump()
    raw["model_options"] = {**raw["model_options"], "stream": True}
    with pytest.raises(ValidationError, match="reserved request keys"):
        CardPolicy.model_validate(raw)


def rating(**change):
    fields = {
        "positive": 1.0,
        "negative": 0.0,
        "wrong_open": False,
        "status": "outdated",
        "useful": 0,
        "not_useful": 0,
        "event_time": None,
    }
    return NoteRating(**{**fields, **change})


def test_an_outdated_note_loses_priority_only_when_the_question_is_about_now():
    settings = load_memory().rating
    now = datetime(2026, 1, 1, tzinfo=UTC)
    current = priority(rating(), now, False, settings)
    stale = priority(rating(), now, True, settings)
    assert stale == pytest.approx(current - 100 * settings.stale_penalty, abs=0.1)
    assert stale < current


def test_a_lesson_without_a_project_belongs_to_no_system():
    assert system_of(None, {"alpha": ("one",)}) is None
    assert system_of("", {"alpha": ("one",)}) is None
    assert system_of("ONE", {"alpha": ("one",)}) == "alpha"


def test_archive_uri_port_must_match_the_configured_service(monkeypatch: pytest.MonkeyPatch):
    def forbidden(*args, **kwargs):
        pytest.fail("a mismatching port must fail before opening Mongo")

    monkeypatch.setattr(archive_access, "MongoClient", forbidden)
    mongo_settings = archive_settings()
    endpoint = Endpoint(host="127.0.0.1", port=27019)
    with pytest.raises(SetupError, match="port differs"):
        connect("mongodb://127.0.0.1:27018", mongo_settings, endpoint)


def test_ssh_host_key_algorithm_must_match_its_wire_format(tmp_path: Path):
    good = tunnel(tmp_path)
    algorithm = b"ssh-ed25519"
    raw = struct.pack(">I", len(algorithm)) + algorithm + struct.pack(">I", 32) + b"\x02" * 32
    fields = good.model_dump()
    fields["public_host_key"] = "ssh-rsa " + base64.b64encode(raw).decode()
    fields["expected_host_key_sha256"] = "SHA256:" + base64.b64encode(
        hashlib.sha256(raw).digest()
    ).decode().rstrip("=")
    with pytest.raises(ValidationError, match="algorithm differs"):
        ModelTunnel.model_validate(fields)


def test_runtime_needs_exactly_one_notes_source(runtime: ModelRuntime):
    raw = runtime.model_dump(mode="json")
    raw["notes"] = None
    dumps = json.dumps(raw)
    with pytest.raises(ValidationError, match="exactly one"):
        ModelRuntime.model_validate_json(dumps)


def test_a_tunnelled_notes_runtime_has_a_tunnel_unit_and_no_local_notes_unit(
    runtime: ModelRuntime, tmp_path: Path
):
    raw = runtime.model_dump(mode="json")
    raw["notes"] = None
    raw["notes_tunnel"] = tunnel(tmp_path).model_dump(mode="json")
    tunnelled = ModelRuntime.model_validate_json(json.dumps(raw))
    units = model_units(tunnelled, load_config())
    assert sorted(units) == [
        "anamnema-encoder.service",
        "anamnema-notes-tunnel.service",
        "anamnema-reranker.service",
    ]


def test_an_external_notes_runtime_adds_no_notes_unit(runtime: ModelRuntime):
    raw = runtime.model_dump(mode="json")
    raw["notes"] = None
    raw["external_notes"] = True
    external = ModelRuntime.model_validate_json(json.dumps(raw))
    assert sorted(model_units(external, load_config())) == [
        "anamnema-encoder.service",
        "anamnema-reranker.service",
    ]


def fake_keyring(tmp_path: Path, output: str) -> Path:
    script = tmp_path / "keyring-tool"
    script.write_text(f"#!/bin/sh\nprintf '%s' '{output}'\n", encoding="utf-8")
    script.chmod(stat.S_IRWXU)
    return script


def service(tmp_path: Path, output: str, limit: int = 65536) -> SecretService:
    policy = tmp_path / "keyring-policy.json"
    policy.write_text(
        json.dumps(
            {
                "max_value_bytes": limit,
                "max_attribute_characters": 64,
                "max_injections": 4,
                "label_prefix": "Test",
            }
        ),
        encoding="utf-8",
    )
    config = load_config().keyring.model_copy(
        update={"executable": str(fake_keyring(tmp_path, output)), "policy": policy}
    )
    return SecretService(config, archive_settings())


def test_keyring_attributes_must_be_nonempty_single_lines(tmp_path: Path):
    secrets = service(tmp_path, "value")
    with pytest.raises(SetupError, match="bounded nonempty single lines"):
        secrets.attributes("", "field")
    with pytest.raises(SetupError, match="bounded nonempty single lines"):
        secrets.attributes("entry", "two\nlines")


def test_a_looked_up_value_over_the_byte_limit_is_refused(tmp_path: Path):
    secrets = service(tmp_path, "far-too-long-for-the-limit", limit=8)
    with pytest.raises(SetupError, match="exceeds configured byte limit"):
        secrets.lookup("entry", "field")
    assert service(tmp_path, "short", limit=8).lookup("entry", "field") == "short"


def test_a_value_that_is_not_valid_text_is_refused_before_any_write(tmp_path: Path):
    secrets = service(tmp_path, "value")
    with pytest.raises(SetupError, match="not valid UTF-8"):
        secrets.store("entry", "field", "broken\ud800value")


def test_answers_cannot_be_saved_into_a_missing_folder(tmp_path: Path):
    target = tmp_path / "missing" / "answers.json"
    answers_config = load_config()
    with pytest.raises(SetupError, match="could not be saved"):
        save_answers(target, answers_config)
    assert not target.parent.exists()


def test_usage_spread_and_plain_line_for_a_day_of_hooks():
    lines = [
        "2026-12-01 08:00:00 [INFO] hook recall session=a context_chars=100 ms=40",
        "2026-12-01 08:01:00 [INFO] hook recall session=b context_chars=50 ms=80",
        "2026-12-01 08:02:00 [WARNING] hook recall session=c failed: timed out",
        "2026-11-30 08:02:00 [INFO] hook recall session=d context_chars=9 ms=1",
    ]
    record = usage_record(lines, datetime(2026, 12, 1).date())
    recall = record["hooks"]["recall"]
    assert (recall["done"], recall["timeouts"], recall["context_chars"]) == (2, 1, 150)
    assert recall["ms"]["max"] == 80
    assert plain_line(record).startswith("2026-12-01: 2 hook runs, 1 timed out")


def test_usage_passes_over_log_lines_that_are_not_hook_runs_and_runs_without_a_time():
    lines = [
        "2026-12-01 08:00:00 [INFO] something unrelated happened",
        "2026-12-01 08:00:01 [INFO] hook recall session=a context_chars=10",
        "2026-12-01 08:00:02 [INFO] hook recall session=b skipped: no prompt",
    ]
    record = usage_record(lines, datetime(2026, 12, 1).date())
    assert record["hooks"] == {
        "recall": {"done": 1, "skipped": 1, "timeouts": 0, "failed": 0, "context_chars": 10}
    }


def test_web_notes_show_their_web_fields_and_mark_only_what_applies():
    policy = web_notes.web_notes_policy()
    fields = web_notes.web_header({"kind": "web", "web_source": "example.org"})
    assert fields["web_source"] == "example.org"
    assert "web_basis" in fields
    plain = {"kind": "web", "web_recheck_after": "2099-01-01", "status": "active"}
    line = web_notes.web_line(plain, "Tea is a drink.", "2026-12-01", policy)
    assert policy.recheck_mark not in line
    assert "outdated" not in line
    unreplaced = {"kind": "web", "status": "outdated"}
    assert "outdated" in web_notes.web_line(unreplaced, "Tea.", "2026-12-01", policy)
    assert "replaced by" not in web_notes.web_line(unreplaced, "Tea.", "2026-12-01", policy)


def test_routes_within_the_budget_are_all_kept_without_embedding():
    routes = [{"condition": "a", "correction": "b"}, {"condition": "c", "exception": True}]

    def forbidden(texts: list[str]) -> list[tuple[float, ...]]:
        pytest.fail("no embedding is needed inside the budget")

    assert routes_for(routes, (1.0,), 5, forbidden) == routes
