"""Real disposable Mongo process; never reuse an operator-supplied database."""

import shutil
import socket
import subprocess
import time

import pytest
from extraction_fixtures import ModelService
from graph_fixtures import disposable_graph
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from service_cleanup import RUNNING, START_SECONDS, THREADS

from anamnema import process_start
from anamnema.graph_store import GraphStore
from anamnema.memory_config import load_memory


@pytest.fixture(autouse=True)
def stop_memory_services():
    yield
    while RUNNING:
        RUNNING.pop().should_exit = True
    while THREADS:
        THREADS.pop().join(START_SECONDS)


@pytest.fixture(autouse=True)
def own_settings(tmp_path, monkeypatch):
    """Every test reads the shipped defaults, never the settings of the machine running it."""
    folder = tmp_path / "user-settings"
    monkeypatch.setenv("ANAMNEMA_SETTINGS", str(folder))
    # The machine's own state folder is never written by a test: the submission journal and
    # every other state default land here, in subprocesses too.
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "user-state"))
    return folder


@pytest.fixture(scope="session")
def graph():
    with disposable_graph() as (driver, _):
        store = GraphStore(driver, load_memory().model_copy(update={"dimensions": 4}))
        store.ensure_schema()
        yield store


@pytest.fixture
def model_service(tmp_path):
    model = tmp_path / "fixture.gguf"
    model.write_bytes(b"GGUF synthetic fixture, not a usable model")
    with ModelService(model) as service:
        yield service


@pytest.fixture(scope="session")
def disposable_mongo(tmp_path_factory: pytest.TempPathFactory):
    executable = shutil.which("mongod")
    if executable is None:
        pytest.fail("Mongo integration requires mongod; missing dependency is not a skipped gate")
    folder = tmp_path_factory.mktemp("anamnema-mongo")
    database_path = folder / "db"
    database_path.mkdir()
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    command = [
        executable,
        "--dbpath",
        str(database_path),
        "--bind_ip",
        "127.0.0.1",
        "--port",
        str(port),
        "--nounixsocket",
        "--noauth",
        "--wiredTigerCacheSizeGB",
        "0.25",
    ]
    uri = f"mongodb://127.0.0.1:{port}"
    client = MongoClient(uri, directConnection=True, serverSelectionTimeoutMS=200)
    with (folder / "process.log").open("w", encoding="utf-8") as output:
        process = process_start.start(command, stdout=output, stderr=output)
        try:
            deadline = time.monotonic() + 30
            while True:
                if process.poll() is not None or time.monotonic() > deadline:
                    pytest.fail(
                        f"disposable mongod failed to start; inspect {folder / 'process.log'}"
                    )
                try:
                    options = client.admin.command("getCmdLineOpts")
                    assert options["parsed"]["storage"]["dbPath"] == str(database_path)
                    break
                except PyMongoError:
                    time.sleep(0.1)
            yield uri, client
        finally:
            client.close()
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
