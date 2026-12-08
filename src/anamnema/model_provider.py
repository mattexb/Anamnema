"""What a notes job needs of a model, local or behind an API: its identity and one chat answer."""

from typing import Protocol

from pydantic import JsonValue


class Provider(Protocol):
    """A model that answers OpenAI-style chat request bodies."""

    identity: dict[str, JsonValue]

    def verify_model(self) -> None:
        """Raise when the model in use is no longer the one identified."""
        ...

    def generate(self, body: dict[str, JsonValue]) -> str:
        """The answer text of one complete reply."""
        ...
