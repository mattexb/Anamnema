"""A writing job on the Claude judge: the local route's structured request, answered by Claude.

The writers build one chat request body (one user message and the answer's JSON schema) for the
local model. This provider answers the same body through the installed Claude command-line judge,
so a job can run on Claude without a second request format. Sampling options in the body are the
local model's and are not passed on: the judge runs the chosen model with its own defaults.
"""

from pydantic import JsonValue

from anamnema.judge_config import JudgeConfig, JudgePolicy
from anamnema.native_judge import NativeJudge
from anamnema.setup_config import SetupError


class ClaudeProvider:
    """One Claude model behind the native judge, answering structured chat request bodies."""

    def __init__(self, config: JudgeConfig, policy: JudgePolicy) -> None:
        self._judge = NativeJudge(config, policy)
        self.identity: dict[str, JsonValue] = {"alias": config.chosen_model, "kind": "claude"}

    @property
    def max_input_bytes(self) -> int:
        """The most prompt bytes the judge accepts."""
        return self._judge.policy.max_input_bytes

    def verify_model(self) -> None:
        """A Claude model has no local file to check; its name is its identity."""

    def generate(self, body: dict[str, JsonValue]) -> str:
        """The structured answer to the body's one user message, as JSON text.

        Raises:
            SetupError: When the body is not one user message with a JSON schema, or the judge
                fails.
        """
        messages = body.get("messages")
        message = messages[0] if isinstance(messages, list) and len(messages) == 1 else None
        content = message.get("content") if isinstance(message, dict) else None
        response = body.get("response_format")
        form = response.get("json_schema") if isinstance(response, dict) else None
        schema = form.get("schema") if isinstance(form, dict) else None
        if not isinstance(content, str) or not isinstance(schema, dict):
            raise SetupError("a Claude writing job needs one user message and an answer schema")
        return self._judge.structured_text(content, schema)
