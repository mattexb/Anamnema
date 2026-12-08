"""``anamnema settings``: the settings and Health page, on this machine only.

The page is separate from the memory service, so it opens when the service or a database is down
and is where such a problem is fixed. It binds to the loopback address on a free port and prints
one address carrying a one-time key; the first visit trades the key for a cookie, and every
request without it is refused. Pages are built on the server from the same settings files the
program reads (``settings_files``), so the page can never disagree with the program; htmx, shipped
inside the package, only refreshes one part at a time, and every form also saves without it.

Sections: Health (``anamnema doctor``), General, Substrates (one per supported assistant),
Models (what runs each prompt, shown as installed) and Prompts (each prompt's text, editable,
with back to original). Every change goes through the same checks as ``anamnema config``.
"""

import argparse
import difflib
import json
import secrets
import socket
import webbrowser
from dataclasses import dataclass
from importlib.resources import files
from typing import Any, cast
from urllib.parse import parse_qs

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from anamnema import config_cli, doctor, settings_files
from anamnema.setup_config import SetupError

COOKIE = "anamnema-settings"
HOST = "127.0.0.1"


@dataclass(frozen=True)
class Field:
    """One setting on the page: where it lives, what it is called and what it does."""

    file: str
    key: str
    label: str
    says: str


@dataclass(frozen=True)
class Prompt:
    """One prompt: the file holding it, the job it does and the model that runs it."""

    file: str
    job: str
    model: str


SECTIONS: dict[str, tuple[Field, ...]] = {
    "general": (
        Field("notes.json", "names.owner", "Your name", "How the notes name you."),
        Field("notes.json", "names.agent", "Your assistant's name", "How the notes name it."),
        Field(
            "briefing.json",
            "context_tokens",
            "Context of the assistant's model",
            "In tokens, such as 200000 or 1000000; every briefing limit is a share of it.",
        ),
        Field(
            "turn_review.json",
            "oddity_report",
            "Oddity report",
            "At each review stop the assistant names what the memory did oddly.",
        ),
    ),
    "claude-code": (
        Field(
            "action_hook.json",
            "foreground_gate.enabled",
            "Warn on foreground test runs",
            "Claude Code blocks the chat until a foreground command ends.",
        ),
        Field(
            "action_hook.json",
            "foreground_gate.extra",
            "Your own test runners",
            'A JSON list of program names, such as ["make test"].',
        ),
    ),
}
PROMPTS = (
    Prompt("notes_prompt.txt", "Write notes from a conversation", "the local notes model"),
    Prompt("snapshot_prompt.txt", "Write the compaction snapshot", "the assistant's model"),
    Prompt("web_extract_prompt.txt", "Take facts from a web page", "the assistant's model"),
    Prompt("web_review_prompt.txt", "Review the facts taken from a page", "the assistant's model"),
)
TITLES = {"general": "General", "claude-code": "Claude Code"}


def _value(field: Field) -> Any:
    value: Any = json.loads(settings_files.text(field.file))
    for part in field.key.split("."):
        value = value[part]
    return value


def _shown(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _changed(field: Field) -> bool:
    change: Any = settings_files.changes(field.file)
    for part in field.key.split("."):
        if not isinstance(change, dict) or part not in change:
            return False
        change = cast(dict[str, Any], change)[part]
    return True


async def _form(request: Request) -> dict[str, str]:
    """A posted form's fields; the page's forms are plain and URL-encoded, one value each."""
    body = (await request.body()).decode("utf-8", errors="replace")
    return {name: values[-1] for name, values in parse_qs(body, keep_blank_values=True).items()}


def create_settings_app(key: str) -> FastAPI:
    """The page's application; ``key`` is the one-time key the printed address carries."""
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    templates = Jinja2Templates(directory=str(files("anamnema").joinpath("page/templates")))
    app.mount("/static", StaticFiles(directory=str(files("anamnema").joinpath("page/static"))))
    session = secrets.token_urlsafe(32)

    @app.middleware("http")
    async def owner_only(request: Request, call_next: Any) -> Response:
        if request.url.path.startswith("/static/") or request.cookies.get(COOKIE) == session:
            return await call_next(request)
        if request.url.path == "/open" and secrets.compare_digest(
            request.query_params.get("key", ""), key
        ):
            response = RedirectResponse("/", status_code=303)
            response.set_cookie(COOKIE, session, httponly=True, samesite="strict")
            return response
        return Response("open the address anamnema settings printed", status_code=403)

    def page(request: Request, template: str, status: int = 200, **context: Any) -> HTMLResponse:
        context.update(
            folder=str(settings_files.folder()), titles=TITLES, current=context.get("current")
        )
        response: HTMLResponse = templates.TemplateResponse(
            request, template, context, status_code=status
        )
        return response

    @app.get("/", response_class=HTMLResponse)
    def health(request: Request) -> HTMLResponse:
        return page(request, "health.html", current="health", report=doctor.report())

    @app.get("/health/lines", response_class=HTMLResponse)
    def health_lines(request: Request) -> HTMLResponse:
        return page(request, "health_lines.html", report=doctor.report())

    @app.get("/section/{name}", response_class=HTMLResponse)
    def section(request: Request, name: str) -> HTMLResponse:
        if name not in SECTIONS:
            return page(request, "missing.html", 404)
        rows = [
            {"field": f, "value": _shown(_value(f)), "changed": _changed(f)} for f in SECTIONS[name]
        ]
        return page(request, "section.html", current=name, name=name, rows=rows)

    @app.post("/section/{name}", response_class=HTMLResponse)
    async def save(request: Request, name: str) -> HTMLResponse:
        form = await _form(request)
        file, key, value = form.get("file", ""), form.get("key", ""), form.get("value", "")
        fields = {(f.file, f.key) for f in SECTIONS.get(name, ())}
        error = None
        if (file, key) not in fields:
            error = "not a setting of this page"
        else:
            try:
                config_cli.set_value(file, key, value)
            except SetupError as exc:
                error = str(exc)
        rows = [
            {"field": f, "value": _shown(_value(f)), "changed": _changed(f)}
            for f in SECTIONS.get(name, ())
        ]
        return page(
            request,
            "section.html",
            current=name,
            name=name,
            rows=rows,
            error=error,
            saved=error is None,
        )

    @app.post("/reset", response_class=HTMLResponse)
    async def reset(request: Request) -> Response:
        form = await _form(request)
        file, key, back = form.get("file", ""), form.get("key", ""), form.get("back", "/")
        if file in config_cli.shipped():
            settings_files.reset(file, key or None)
        return RedirectResponse(back if back.startswith("/") else "/", status_code=303)

    @app.get("/prompts", response_class=HTMLResponse)
    def prompts(request: Request) -> HTMLResponse:
        rows = [
            {"prompt": p, "changed": settings_files.source(p.file) is not None} for p in PROMPTS
        ]
        return page(request, "prompts.html", current="prompts", rows=rows)

    @app.get("/prompts/{file}", response_class=HTMLResponse)
    def prompt(request: Request, file: str, changes: bool = False) -> HTMLResponse:
        chosen = next((p for p in PROMPTS if p.file == file), None)
        if chosen is None:
            return page(request, "missing.html", 404)
        text = settings_files.text(file)
        diff = (
            list(
                difflib.unified_diff(
                    settings_files.packaged_text(file).splitlines(),
                    text.splitlines(),
                    "original",
                    "yours",
                    lineterm="",
                )
            )
            if changes
            else None
        )
        return page(
            request,
            "prompt.html",
            current="prompts",
            prompt=chosen,
            text=text,
            diff=diff,
            changed=settings_files.source(file) is not None,
        )

    @app.post("/prompts/{file}", response_class=HTMLResponse)
    async def save_prompt(request: Request, file: str) -> Response:
        text = (await _form(request)).get("text", "")
        if file not in {p.file for p in PROMPTS}:
            return page(request, "missing.html", 404)
        settings_files.save(file, text if text.endswith("\n") else text + "\n")
        return RedirectResponse(f"/prompts/{file}", status_code=303)

    @app.get("/models", response_class=HTMLResponse)
    def models(request: Request) -> HTMLResponse:
        return page(request, "models.html", current="models", prompts=PROMPTS)

    return app


def add_settings(parser: argparse.ArgumentParser) -> None:
    """``anamnema settings [--port N] [--no-browser]``."""
    parser.add_argument("--port", type=int, default=0, help="default: a free port")
    parser.add_argument("--no-browser", action="store_true", help="only print the address")


def run_settings(args: argparse.Namespace) -> int:
    """Serve the page until interrupted; its address, with the one-time key, is printed once."""
    key = secrets.token_urlsafe(24)
    listener = socket.socket()
    listener.bind((HOST, args.port))
    address = f"http://{HOST}:{listener.getsockname()[1]}/open?key={key}"
    print(json.dumps({"settings_page": address, "stop": "Ctrl+C"}), flush=True)
    if not args.no_browser:
        webbrowser.open(address)
    server = uvicorn.Server(uvicorn.Config(create_settings_app(key), log_level="warning"))
    server.run(sockets=[listener])
    return 0
