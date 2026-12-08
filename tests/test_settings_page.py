"""The settings and Health page: owner only, built from the settings in effect, every change
checked like ``anamnema config``, every edit reversible."""

import argparse
import json

import pytest
from fastapi.testclient import TestClient

from anamnema import settings_files, settings_page

KEY = "one-time-key"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        settings_page.doctor,
        "report",
        lambda: {
            "healthy": False,
            "checks": [
                {"name": "models", "status": "fail", "says": "encoder silent", "fix": "fix it"},
                {"name": "settings", "status": "ok", "says": "all as shipped", "fix": ""},
            ],
        },
    )
    page = TestClient(settings_page.create_settings_app(KEY))
    assert page.get(f"/open?key={KEY}", follow_redirects=False).status_code == 303
    return page


def test_without_the_key_nothing_opens():
    stranger = TestClient(settings_page.create_settings_app(KEY))
    assert stranger.get("/").status_code == 403
    assert stranger.get("/open?key=wrong").status_code == 403
    assert stranger.get("/static/anamnema.css").status_code == 200


def test_health_shows_each_line_with_its_fix(client):
    page = client.get("/").text
    assert "encoder silent" in page
    assert "fix it" in page
    assert 'hx-get="/health/lines"' in page
    assert "all as shipped" in client.get("/health/lines").text


def test_a_section_shows_values_and_saves_a_checked_change(client):
    page = client.get("/section/general").text
    assert 'value="Owner"' in page
    assert 'value="200000"' in page
    saved = client.post(
        "/section/general", data={"file": "notes.json", "key": "names.owner", "value": "Robin"}
    )
    assert "Saved." in saved.text
    assert "changed" in saved.text
    assert json.loads(settings_files.text("notes.json"))["names"]["owner"] == "Robin"
    refused = client.post(
        "/section/general", data={"file": "briefing.json", "key": "context_tokens", "value": "x"}
    )
    assert "Not saved: context_tokens takes a number, not a text" in refused.text
    foreign = client.post(
        "/section/general", data={"file": "speech.json", "key": "secret_mask", "value": "x"}
    )
    assert "not a setting of this page" in foreign.text
    assert client.get("/section/claude-code").status_code == 200
    assert client.get("/section/nothing").status_code == 404


def test_back_to_original_resets_one_key(client):
    client.post(
        "/section/general", data={"file": "notes.json", "key": "names.owner", "value": "Robin"}
    )
    back = client.post(
        "/reset",
        data={"file": "notes.json", "key": "names.owner", "back": "/section/general"},
        follow_redirects=False,
    )
    assert back.headers["location"] == "/section/general"
    assert settings_files.source("notes.json") is None
    elsewhere = client.post(
        "/reset",
        data={"file": "nothing.json", "back": "https://example.com"},
        follow_redirects=False,
    )
    assert elsewhere.headers["location"] == "/"


def test_a_prompt_is_edited_compared_and_restored(client):
    assert "Write notes from a conversation" in client.get("/prompts").text
    assert "{slice}" in client.get("/prompts/notes_prompt.txt").text
    assert (
        "None: this is the shipped text."
        in client.get("/prompts/notes_prompt.txt?changes=true").text
    )
    client.post("/prompts/notes_prompt.txt", data={"text": "my prompt {slice}"})
    assert settings_files.text("notes_prompt.txt") == "my prompt {slice}\n"
    diff = client.get("/prompts/notes_prompt.txt?changes=true").text
    assert 'class="added"' in diff
    assert 'class="removed"' in diff
    client.post("/prompts/notes_prompt.txt", data={"text": "ends well\n"})
    assert settings_files.text("notes_prompt.txt") == "ends well\n"
    assert client.get("/prompts/other.txt").status_code == 404
    assert client.post("/prompts/other.txt", data={"text": "x"}).status_code == 404
    assert "Runs on local" in client.get("/prompts").text
    assert "snapshot worker" in client.get("/prompts/snapshot_prompt.txt").text


def test_the_command_prints_the_address_and_serves_until_stopped(monkeypatch, capsys):
    opened, served = [], []
    monkeypatch.setattr(settings_page.webbrowser, "open", opened.append)

    class Server:
        def __init__(self, config):
            self.config = config

        def run(self, sockets):
            served.append(sockets[0].getsockname()[0])
            sockets[0].close()

    monkeypatch.setattr(settings_page.uvicorn, "Server", Server)
    args = argparse.Namespace(port=0, no_browser=False)
    assert settings_page.run_settings(args) == 0
    address = json.loads(capsys.readouterr().out)["settings_page"]
    assert address.startswith("http://127.0.0.1:")
    assert "/open?key=" in address
    assert opened == [address]
    assert served == ["127.0.0.1"]
    settings_page.run_settings(argparse.Namespace(port=0, no_browser=True))
    assert len(opened) == 1


API_FORM = {
    "action": "add",
    "name": "mine",
    "url": "https://models.example.test/v1",
    "model": "example-large",
    "keyring_entry": "example",
    "keyring_field": "key",
}


def test_models_show_each_job_and_take_an_api_model(client, monkeypatch):
    page = client.get("/models").text
    assert "Write briefings" in page
    assert "the notes model installed on this machine" in page
    assert "Saved." in client.post("/models", data=API_FORM).text
    moved = client.post("/models", data={"action": "job", "job": "web-facts", "model": "mine"})
    assert "Saved." in moved.text
    assert settings_page.model_choice.model_choice().jobs["web-facts"] == "mine"
    assert "Runs on mine" in client.get("/prompts").text
    refused = client.post("/models", data={"action": "job", "job": "notes", "model": "claude"})
    assert "not saved:" in refused.text
    assert settings_page.model_choice.model_choice().jobs["notes"] == "local"
    bad = client.post("/models", data={**API_FORM, "name": "plain", "url": "http://x.test"})
    assert "not saved:" in bad.text
    assert "unknown change" in client.post("/models", data={"action": "other"}).text

    monkeypatch.setattr(settings_page, "keyring_lookup", lambda args: lambda e, f: "secret-token")
    monkeypatch.setattr(settings_page.model_choice, "check", lambda provider: "answers fine")
    checked = client.post("/models", data={"action": "check", "name": "mine"})
    assert "mine: answers fine" in checked.text
    local = client.post("/models", data={"action": "check", "name": "local"})
    assert "only an API model can be checked" in local.text
    client.post("/models", data={"action": "job", "job": "web-facts", "model": "claude"})
    assert "Saved." in client.post("/models", data={"action": "remove", "name": "mine"}).text
    assert "mine" not in settings_page.model_choice.model_choice().models


def test_the_command_takes_a_port_and_can_skip_the_browser():
    parser = argparse.ArgumentParser()
    settings_page.add_settings(parser)
    args = parser.parse_args(["--port", "8123", "--no-browser"])
    assert (args.port, args.no_browser) == (8123, True)
