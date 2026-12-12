"""The link-entities command: bounds, dry-run counting and apply with a real model process."""

import json

from extraction_fixtures import completion
from test_memory_workflow import _cli_options
from test_memory_workflow import memory_workflow as memory_workflow

from anamnema.cli import main

UNUSED = ("--search-config", "--retrieval-config")


def link_options(memory_workflow, model_service, tmp_path, serve_args=()):
    owner, _, engine, encoder, _, _, _, archive = memory_workflow
    options = _cli_options(
        owner,
        engine,
        encoder,
        archive,
        tmp_path,
        model_service.port,
        typed=True,
        serve_args=serve_args,
    )
    kept: list[str] = []
    skip = False
    for value in options:
        if skip:
            skip = False
        elif value in UNUSED:
            skip = True
        else:
            kept.append(value)
    return owner, kept


def test_a_limit_that_is_not_positive_is_refused(memory_workflow, model_service, tmp_path, capsys):
    _, options = link_options(memory_workflow, model_service, tmp_path)
    assert main(["link-entities", "--limit", "0", *options]) == 2
    assert "--limit must be positive" in capsys.readouterr().err


def test_a_dry_run_counts_the_due_notes_and_writes_nothing(
    memory_workflow, model_service, tmp_path, capsys
):
    owner, options = link_options(memory_workflow, model_service, tmp_path)
    assert main(["link-entities", *options]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "dry-run"
    assert report["due"] == 1
    assert report["version"]
    assert not model_service.calls
    assert owner


def test_apply_without_a_model_file_is_refused_by_a_service_without_one(
    memory_workflow, model_service, tmp_path, capsys
):
    _, options = link_options(memory_workflow, model_service, tmp_path)
    assert main(["link-entities", "--apply", *options]) == 2
    assert "no model" in capsys.readouterr().err
    assert not model_service.calls


def test_a_client_with_no_model_links_on_the_service_model(
    memory_workflow, model_service, tmp_path, capsys
):
    """The client names no model file: `anamnema serve`, given the entity model, judges."""
    serve_args = ("--entity-links-model-file", str(model_service.model_file))
    _, options = link_options(memory_workflow, model_service, tmp_path, serve_args)
    row = {"entities": [], "ambiguous": [], "new": []}
    model_service.chat_replies.append(completion(json.dumps({"links": {"n1": row}})))
    assert main(["link-entities", "--apply", *options]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "apply" and report["notes"] == 1 and report["status"] == "complete"
    assert report["written"] == 1
    assert main(["link-entities", *options]) == 0
    assert json.loads(capsys.readouterr().out)["due"] == 0
