"""Test doubles for the live code path.

:class:`MockMessagesAPI` is a local stand-in for the Anthropic Messages API. The
real ``anthropic`` client talks to it over HTTP as if it were the API, so a whole
mission can run through :class:`~agent_triad.llm.AnthropicLLM` and the SDK with
no key and no network. It does two jobs:

* It answers from the same generator scripts :class:`~agent_triad.llm.ScriptedLLM`
  uses, picking the script by the request's ``model`` name.
* It checks every request against the transcript rules the real API enforces and
  answers 400 when one is broken, so a malformed tool loop fails loudly.

It imitates the API's shape, not a model's judgment. A mission that passes here
has a correct wire format. Whether a real model makes good decisions is a
separate question that only a live run answers.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import TracebackType
from typing import Any

from .llm import AnthropicLLM, Script, play

_TOOL_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


class MockMessagesAPI:
    """Serve ``POST /v1/messages`` on localhost from scripts, enforcing the API's rules.

    Use it as a context manager::

        with MockMessagesAPI({"tracker": tracker_script, ...}) as api:
            team = build_team(api.llms(), toolbox, grants)
            result = team.run("...")
        assert not api.rejected

    Args:
        scripts: Model name to script. Keying them by role name makes ``llms()``
            a ready-made ``llm`` mapping for ``build_team``.
        overloaded: Answer this many requests with a 529 first, to exercise retries.
    """

    def __init__(self, scripts: Mapping[str, Script], *, overloaded: int = 0) -> None:
        self.scripts = dict(scripts)
        self.requests: list[dict[str, Any]] = []  # every request body, in order
        self.rejected: list[str] = []  # every rule violation found
        self._overloaded = overloaded
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None

    def __enter__(self) -> MockMessagesAPI:
        api = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("content-length", 0))
                status, payload = api.respond(self.path, json.loads(self.rfile.read(length)))
                body = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.send_header("retry-after-ms", "10")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                pass  # keep test output quiet

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None

    @property
    def url(self) -> str:
        if self._server is None:
            raise RuntimeError("MockMessagesAPI is not running; use it in a `with` block")
        return f"http://127.0.0.1:{self._server.server_port}"

    def llm(self, model: str, **options: Any) -> AnthropicLLM:
        """An :class:`AnthropicLLM` that reaches this server through the real SDK client."""
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                'The mock API is driven by the anthropic client: pip install "agent-triad[live]"'
            ) from exc
        client = anthropic.Anthropic(
            api_key="mock-key",
            base_url=self.url,
            http_client=anthropic.DefaultHttpxClient(trust_env=False),  # ignore proxy settings
        )
        return AnthropicLLM(model, client=client, **options)

    def llms(self) -> dict[str, AnthropicLLM]:
        """One backend per script, keyed by model name."""
        return {model: self.llm(model) for model in self.scripts}

    def respond(self, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Answer one request. Returns (HTTP status, JSON payload)."""
        with self._lock:
            self.requests.append(body)
            if self._overloaded > 0:
                self._overloaded -= 1
                return 529, _error("overloaded_error", "Overloaded")
        if path.split("?")[0] != "/v1/messages":
            return 404, _error("not_found_error", f"No such endpoint: {path}")
        problems = check_request(body)
        if not problems and body["model"] not in self.scripts:
            return 404, _error("not_found_error", f"model: {body['model']}")
        if problems:
            with self._lock:
                self.rejected.extend(problems)
            return 400, _error("invalid_request_error", "; ".join(problems))

        messages = body["messages"]
        step = play(self.scripts[body["model"]], messages)
        turn = sum(1 for message in messages if message["role"] == "assistant") + 1
        thought = f"Turn {turn} for {body['model']}."
        content: list[dict[str, Any]] = [
            {"type": "thinking", "thinking": thought, "signature": _sign(thought)}
        ]
        if isinstance(step, str):
            content.append({"type": "text", "text": step})
        else:
            content += [
                {"type": "tool_use", "id": f"toolu_{turn:02d}_{i}", "name": name, "input": args}
                for i, (name, args) in enumerate(step)
            ]
        prefix = _tokens(body.get("system"), body.get("tools"), messages[:-1])
        return 200, {
            "id": f"msg_mock_{len(self.requests):04d}",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": content,
            "stop_reason": "end_turn" if isinstance(step, str) else "tool_use",
            "stop_sequence": None,
            "usage": {
                # With caching on, everything before the newest message is read from cache.
                "input_tokens": _tokens(messages[-1]),
                "cache_read_input_tokens": prefix if "cache_control" in body else 0,
                "cache_creation_input_tokens": 0,
                "output_tokens": _tokens(content),
            },
        }


def check_request(body: dict[str, Any]) -> list[str]:
    """Return every way a Messages request breaks the API's transcript rules."""
    problems: list[str] = []
    if not isinstance(body.get("model"), str):
        problems.append("model: a model name is required")
    max_tokens = body.get("max_tokens")
    if not isinstance(max_tokens, int) or max_tokens < 1:
        problems.append("max_tokens: must be a positive integer")
    if "cache_control" in body and body["cache_control"].get("type") != "ephemeral":
        problems.append("cache_control.type: must be 'ephemeral'")

    tool_names: set[str] = set()
    for i, tool in enumerate(body.get("tools") or []):
        name = tool.get("name", "")
        if not _TOOL_NAME.match(name):
            problems.append(f"tools.{i}.name: {name!r} is not a valid tool name")
        if name in tool_names:
            problems.append(f"tools.{i}.name: {name!r} is defined twice")
        tool_names.add(name)
        if (tool.get("input_schema") or {}).get("type") != "object":
            problems.append(f"tools.{i}.input_schema.type: must be 'object'")

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return [*problems, "messages: at least one message is required"]
    if messages[0].get("role") != "user":
        problems.append("messages.0: the first message must have the user role")
    if messages[-1].get("role") != "user":
        problems.append("messages: the last message must have the user role")

    awaiting: list[str] = []  # tool_use ids the next user message has to answer
    for i, message in enumerate(messages):
        role, content = message.get("role"), message.get("content")
        where = f"messages.{i}"
        if i and role == messages[i - 1].get("role"):
            problems.append(f"{where}: roles must alternate between user and assistant")
        blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
        if not blocks:
            problems.append(f"{where}: content must not be empty")
            continue
        if any(b.get("type") == "text" and not b.get("text") for b in blocks):
            problems.append(f"{where}: text blocks must not be empty")
        if role == "assistant":
            awaiting = [b.get("id", "") for b in blocks if b.get("type") == "tool_use"]
            for block in blocks:
                if block.get("type") == "tool_use" and block.get("name") not in tool_names:
                    problems.append(f"{where}: tool_use names a tool that is not in `tools`")
                thinking_ok = block.get("signature") == _sign(block.get("thinking", ""))
                if block.get("type") == "thinking" and not thinking_ok:
                    problems.append(f"{where}: a thinking block was changed or lost its signature")
        else:
            results = [b for b in blocks if b.get("type") == "tool_result"]
            answered = [b.get("tool_use_id", "") for b in results]
            if sorted(answered) != sorted(awaiting):
                problems.append(
                    f"{where}: tool_result ids {answered} do not match the tool_use ids "
                    f"{awaiting} in the previous message"
                )
            if blocks[: len(results)] != results:
                problems.append(f"{where}: tool_result blocks must come before other content")
            if any(not isinstance(b.get("is_error", False), bool) for b in results):
                problems.append(f"{where}: tool_result.is_error must be a boolean")
            awaiting = []
    return problems


def _error(kind: str, message: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": kind, "message": message}}


def _sign(thinking: str) -> str:
    return hashlib.sha256(f"mock-signature:{thinking}".encode()).hexdigest()[:24]


def _tokens(*parts: Any) -> int:
    """A rough token count: about four characters each."""
    return sum(len(json.dumps(part, default=str)) for part in parts if part) // 4
