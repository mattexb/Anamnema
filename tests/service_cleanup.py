"""Shared teardown for test servers, independent of how each app was started."""

import threading

import uvicorn

RUNNING: list[uvicorn.Server] = []
THREADS: list[threading.Thread] = []
START_SECONDS = 10.0
