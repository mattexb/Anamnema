"""The real memory service on a free loopback port, for tests that drive the typed CLI.

The typed commands open no store: a test that runs them starts this service over its own test
graph and engine, and the CLI reaches the memory only through it.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any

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
