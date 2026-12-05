"""Exercise urllib's actual short-stream and Range transport against a loopback server."""

import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_resource_download import downloads as downloads
from test_resource_download import resource as resource

from anamnema.resource_download import ResourceDownloads
from anamnema.resource_transfer import DownloadInterrupted


def test_real_short_http_body_resumes_in_a_new_downloader(downloads, resource, monkeypatch):
    payload = b"synthetic weights"
    requests: list[str | None] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requested = self.headers.get("Range")
            requests.append(requested)
            self.send_response(206 if requested else 200)
            if requested:
                assert requested == "bytes=8-"
                self.send_header("Content-Range", "bytes 8-16/17")
            self.send_header("Content-Length", str(9 if requested else 17))
            self.end_headers()
            self.wfile.write(payload[8:] if requested else payload[:8])
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    real = urllib.request.build_opener()

    class LocalTransport:
        def open(self, request, timeout):
            # Only the test transport rewrites HTTPS to a loopback HTTP fixture.
            local = urllib.request.Request(
                f"http://127.0.0.1:{server.server_port}/weights",
                headers=dict(request.header_items()),
            )
            return real.open(local, timeout=timeout)

    monkeypatch.setattr(
        "anamnema.resource_download.urllib.request.build_opener", lambda *_: LocalTransport()
    )
    try:
        with pytest.raises(DownloadInterrupted, match="short stream"):
            downloads.fetch(resource)
        restarted = ResourceDownloads(downloads.root, downloads.policy)
        assert restarted.fetch(resource)[0].read_bytes() == payload
        assert requests == [None, "bytes=8-"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
