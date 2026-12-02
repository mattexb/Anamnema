"""Search service refusals: policy, credential, transport faults and malformed answers."""

import json
import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from search_fixtures import SearchHTTP
from test_search_services import connection

from anamnema.readiness import ServiceNotReady
from anamnema.search_services import (
    CPUEncoder,
    CPUReranker,
    LocalJSON,
    SearchServices,
    load_search_services,
)
from anamnema.setup_config import Endpoint, SetupError


@contextmanager
def answering(status: int) -> Iterator[int]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def local(port: int, **changes: Any) -> LocalJSON:
    policy = load_search_services().model_copy(update={"dimensions": 4, **changes})
    return LocalJSON(Endpoint(host="127.0.0.1", port=port), policy, "fixture-search-token", 1.0)


def test_a_passage_overlap_must_leave_a_step() -> None:
    data = json.loads(load_search_services().model_dump_json())
    size = data["input_characters"]
    dumps = json.dumps({**data, "chunk_overlap": size})
    with pytest.raises(ValidationError, match="overlap must be smaller than its size"):
        SearchServices.model_validate_json(dumps)


def test_a_policy_file_that_is_missing_or_invalid_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SetupError, match=r"invalid search service policy \(FileNotFoundError\)"):
        load_search_services(tmp_path / "absent.json")
    invalid = tmp_path / "policy.json"
    invalid.write_text("{}", encoding="utf-8")
    with pytest.raises(SetupError, match=r"invalid search service policy \(ValidationError\)"):
        load_search_services(invalid)


def test_a_credential_that_is_empty_or_holds_a_space_is_refused() -> None:
    policy = load_search_services()
    for token in ("", "two words", "tab\there"):
        local_endpoint = Endpoint(host="127.0.0.1", port=1)
        with pytest.raises(SetupError, match="needs a valid project bearer credential"):
            LocalJSON(local_endpoint, policy, token, 1.0)


def test_a_request_over_the_bound_is_never_sent() -> None:
    with SearchHTTP() as server:
        small = connection(server, max_request_bytes=20)
        with pytest.raises(SetupError, match="request exceeds configured bound"):
            small.call("/tokenize", {"content": "x" * 100, "add_special": False})
        assert server.calls == []


def test_a_service_that_is_loading_or_down_is_not_ready_yet() -> None:
    with answering(503) as port:
        unready_service = local(port)
        with pytest.raises(ServiceNotReady, match=r"not ready \(HTTP 503\)"):
            unready_service.call("/tokenize", {"content": "x"})
    with answering(500) as port:
        rejecting_service = local(port)
        with pytest.raises(SetupError, match=r"rejected request \(HTTP 500\)"):
            rejecting_service.call("/tokenize", {"content": "x"})
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        closed = reserved.getsockname()[1]
    closed_service = local(closed)
    with pytest.raises(ServiceNotReady, match="call failed"):
        closed_service.call("/tokenize", {"content": "x"})


def test_an_answer_that_is_not_a_json_object_is_a_setup_error() -> None:
    with SearchHTTP() as server:
        server.override["/tokenize"] = ["not", "an", "object"]
        answering_connection = connection(server)
        with pytest.raises(SetupError, match=r"call failed \(ValidationError\)"):
            answering_connection.call("/tokenize", {"content": "x", "add_special": False})


def test_an_encoder_whose_tokenizer_answers_badly_is_refused() -> None:
    with SearchHTTP() as server:
        server.override["/tokenize"] = {"tokens": "not a list"}
        cpu_encoder = CPUEncoder(connection(server))
        with pytest.raises(SetupError, match="tokenizer returned invalid tokens"):
            cpu_encoder.within_tokens("text")


def test_a_text_that_cannot_fit_its_token_limit_is_refused() -> None:
    with SearchHTTP() as server:
        tiny = CPUEncoder(connection(server, max_tokens=1))
        with pytest.raises(SetupError, match="could not fit its configured token limit"):
            tiny.within_tokens("abc")
        assert not any(path == "/detokenize" for path, _ in server.calls)


def test_a_detokenizer_that_answers_badly_or_never_fits_is_refused() -> None:
    with SearchHTTP() as server:
        server.override["/detokenize"] = {"content": 5}
        encoder = CPUEncoder(connection(server, max_tokens=20))
        with pytest.raises(SetupError, match="detokenizer returned invalid content"):
            encoder.within_tokens("x" * 50)
    with SearchHTTP() as server:
        server.override["/detokenize"] = {"content": "y" * 19}
        encoder = CPUEncoder(connection(server, max_tokens=20))
        with pytest.raises(SetupError, match="could not fit its configured token limit"):
            encoder.within_tokens("x" * 50)
        assert any(path == "/detokenize" for path, _ in server.calls)


def test_an_encoder_answer_that_is_not_rows_of_objects_is_refused() -> None:
    with SearchHTTP() as server:
        encoder = CPUEncoder(connection(server))
        server.override["/v1/embeddings"] = {"data": "none"}
        with pytest.raises(SetupError, match="returned no indexed vectors"):
            encoder.encode(["fourteen"], passage=False)
        server.override["/v1/embeddings"] = {"data": [[1, 0, 0, 0]]}
        with pytest.raises(SetupError, match="returned an invalid vector row"):
            encoder.encode(["fourteen"], passage=False)


def test_a_reranker_refuses_a_bad_document_count_and_bad_answers() -> None:
    with SearchHTTP() as server:
        ranker = CPUReranker(connection(server, max_documents=2))
        for documents in ([], ["a", "b", "c"]):
            with pytest.raises(SetupError, match="document count violates configured limit"):
                ranker.scores("question", documents)
        server.override["/v1/rerank"] = {"results": "none"}
        with pytest.raises(SetupError, match="returned no indexed scores"):
            ranker.scores("question", ["a"])
        server.override["/v1/rerank"] = {"results": ["row"]}
        with pytest.raises(SetupError, match="returned an invalid score row"):
            ranker.scores("question", ["a"])


def test_an_answer_over_the_response_bound_is_refused() -> None:
    with SearchHTTP() as server:
        small = connection(server, max_response_bytes=5)
        with pytest.raises(SetupError, match="response exceeds configured bound"):
            small.call("/tokenize", {"content": "abc", "add_special": False})


def test_a_reranker_refuses_repeated_or_missing_indexes() -> None:
    with SearchHTTP() as server:
        ranker = CPUReranker(connection(server))
        server.override["/v1/rerank"] = {
            "results": [{"index": 0, "relevance_score": 1.0}, {"index": 0, "relevance_score": 2.0}]
        }
        with pytest.raises(SetupError, match="duplicate or invalid score indexes"):
            ranker.scores("question", ["a", "b"])
        server.override["/v1/rerank"] = {"results": [{"index": 0, "relevance_score": 1.0}]}
        with pytest.raises(SetupError, match="indexes differ from requested documents"):
            ranker.scores("question", ["a", "b"])
