"""The real memory service on a free loopback port, for tests that drive the typed CLI.

The typed commands open no store: a test that runs them starts this service over its own test
graph and engine, and the CLI reaches the memory only through it.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any, cast

import uvicorn

from anamnema.service_config import ServiceSettings, load_service

SERVICE_ENTRY = ("service/local", "token")
RUNNING: list[uvicorn.Server] = []
THREADS: list[threading.Thread] = []
START_SECONDS = 10.0


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def service_settings(instance: str, port: int, **changes: Any) -> ServiceSettings:
    """The packaged service settings on ``port`` with one access entry for ``instance``."""
    data = load_service().model_dump(mode="json")
    data["bind"] = {**data["bind"], "host": "127.0.0.1", "port": port, "scheme": "http"}
    data["access"] = [{"instance": instance, "entry": SERVICE_ENTRY[0], "field": SERVICE_ENTRY[1]}]
    data.update(changes)
    return ServiceSettings.model_validate_json(json.dumps(data))


def serve_app(app: Any, port: int) -> None:
    """Run any ASGI app on ``port`` in a thread until the test ends."""
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", access_log=False)
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    deadline = time.monotonic() + START_SECONDS
    while not server.started:
        if time.monotonic() > deadline:
            raise RuntimeError("memory service fixture did not start")
        time.sleep(0.02)
    RUNNING.append(server)


def stop_all() -> None:
    """Stop every service and wait until each has closed its stores."""
    while RUNNING:
        RUNNING.pop().should_exit = True
    while THREADS:
        THREADS.pop().join(START_SECONDS)


def serve_cli(argv: list[str], port: int) -> None:
    """Run ``anamnema serve`` with ``argv`` in a thread, as the service is run in production:
    its own settings build its engine. It serves until the test ends, then closes its stores."""
    from anamnema import memory_cli
    from anamnema.cli import _parser  # pyright: ignore[reportPrivateUsage]

    real = memory_cli.uvicorn
    started = threading.Event()

    class Shim:
        """``uvicorn.run`` that the fixture can stop."""

        @staticmethod
        def run(app: Any, **options: Any) -> None:
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
            )
            RUNNING.append(server)
            started.set()
            server.run()

    memory_cli.uvicorn = Shim  # type: ignore[assignment]
    try:
        args = _parser().parse_args(argv)
        # run_memory, not main: it prints nothing into a later test's captured output.
        thread = threading.Thread(target=memory_cli.run_memory, args=(args,), daemon=True)
        thread.start()
        THREADS.append(thread)
        if not started.wait(START_SECONDS * 3):
            raise RuntimeError("anamnema serve did not start")
    finally:
        memory_cli.uvicorn = real
    deadline = time.monotonic() + START_SECONDS
    while not RUNNING[-1].started:
        if time.monotonic() > deadline:
            raise RuntimeError("anamnema serve did not bind")
        time.sleep(0.02)


def graph_commands(
    store: Any,
    instance: str,
    encoder: Any = None,
    pictures: Any = None,
    builders: tuple[Any, Any] = (None, None),
    clean: Any = None,
    limits: dict[str, Any] | None = None,
    naming: Any = None,
    linker: Any = None,
    entity_writer: Any = None,
    briefer: Any = None,
) -> Any:
    """A client of the graph command routes, registered as the memory service registers them,
    over ``store`` for ``instance``; ``encoder`` serves the lesson hand writes, and
    ``builders`` (cards, lessons) the builds on the service's model."""
    import uuid
    from types import SimpleNamespace

    from anamnema.card_graph import CardGraph
    from anamnema.card_operations import CardRequest, card_operation
    from anamnema.card_policy import card_policy
    from anamnema.entity_questions import EntityQuestions
    from anamnema.lesson_policy import lesson_policy
    from anamnema.memory_client import MemoryClient
    from anamnema.memory_service import (
        NotesBatchRequest,
        QuestionsRequest,
        graph_command_routes,
        notes_batch,
    )
    from anamnema.retrieval_config import load_retrieval
    from anamnema.service_http import JsonService

    port = free_port()
    settings = service_settings(instance, port, **(limits or {}))
    bearer = f"bearer-{uuid.uuid4().hex}"
    service = JsonService(settings, {instance: bearer}, "graph commands")
    engine = SimpleNamespace(
        store=store,
        encoder=encoder,
        lesson_settings=lesson_policy(),
        card_graph=CardGraph(store, card_policy()),
        sources=None,
        retriever=SimpleNamespace(settings=load_retrieval()),
        pictures=pictures,
        cards=builders[0],
        lessons=builders[1],
        clean=clean,
        naming=naming,
        linker=linker,
        entity_writer=entity_writer,
        briefer=briefer,
    )
    graph_command_routes(service, settings, cast(Any, engine))
    service.post(
        settings.notes_batch_path,
        NotesBatchRequest,
        lambda owner, body: notes_batch(store, owner, body),
        "notes",
    )
    cards = CardGraph(store, card_policy())
    service.post(
        settings.card_path,
        CardRequest,
        lambda owner, body: card_operation(cards, owner, body),
        "cards",
    )
    service.post(
        settings.entity_questions_path,
        QuestionsRequest,
        lambda owner, body: EntityQuestions(store).questions(owner, body.limit),
        "questions",
    )
    serve_app(service.app, port)
    return MemoryClient(settings, bearer)


def remote(store: Any, args: Any, encoder: Any = None) -> dict[str, Any]:
    """One graph command through the service, as the command line runs it."""
    from anamnema.remote_cli import run_remote

    return run_remote(args, graph_commands(store, args.instance, encoder))


def typed(bearer: str, request_id: str | None = None, **more: str) -> dict[str, str]:
    """The headers of a typed command: the bearer, the API version and, for a write, its
    request id."""
    from anamnema.service_protocol import API_HEADER, API_VERSION, REQUEST_HEADER

    headers = {"Authorization": f"Bearer {bearer}", API_HEADER: str(API_VERSION), **more}
    if request_id is not None:
        headers[REQUEST_HEADER] = request_id
    return headers
