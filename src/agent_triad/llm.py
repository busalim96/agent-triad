"""Model backends. Agents talk to an :class:`LLM`, so you can swap the model and keep the team.

The transcript uses the Anthropic Messages shape (a role plus content blocks) as
its internal format, which makes :class:`AnthropicLLM` a thin pass-through. To
add another provider, implement ``complete`` and translate to and from that shape.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Generator
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_MODEL = "claude-opus-5-5"


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0  # everything the model read, cached or not
    output_tokens: int = 0
    cache_read_tokens: int = 0  # the part of input_tokens served from the prompt cache

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
        )


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    input: dict[str, Any]


@dataclass(frozen=True)
class LLMResponse:
    content: Any  # the assistant's content blocks; appended to the transcript unchanged
    text: str
    tool_calls: list[ToolCall]
    stop_reason: str  # "tool_use", "end_turn", "max_tokens", "refusal", ...
    usage: Usage = Usage()


class LLM(Protocol):
    def complete(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse: ...


class AnthropicLLM:
    """Claude through the Anthropic API. Reads ``ANTHROPIC_API_KEY`` from the environment.

    Safe to share between agents. Pass a different ``model`` per role to put a
    stronger model on the Commander and a faster one on the Tracker.

    ``cache`` turns on automatic prompt caching, so each step of an agent's loop
    re-reads the steps before it at a fraction of the input price. Set it to
    False on platforms that reject a top-level ``cache_control``.
    """

    def __init__(
        self,
        model: str | None = None,
        *,
        max_tokens: int = 16_000,
        cache: bool = True,
        client: Any = None,
    ) -> None:
        if client is None:
            try:
                import anthropic  # imported here so the core package has no dependencies
            except ImportError as exc:
                raise ImportError(
                    'AnthropicLLM needs the anthropic package: pip install "agent-triad[live]"'
                ) from exc
            client = anthropic.Anthropic()
        self._client = client
        self.model = model or os.getenv("TRIAD_MODEL", DEFAULT_MODEL)
        self.max_tokens = max_tokens
        self.cache = cache

    def complete(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
        }
        if tools:
            request["tools"] = tools
        if self.cache:
            request["cache_control"] = {"type": "ephemeral"}
        message = self._client.messages.create(**request)
        blocks = message.content
        cache_read = message.usage.cache_read_input_tokens or 0
        cache_write = message.usage.cache_creation_input_tokens or 0
        return LLMResponse(
            content=blocks,  # includes thinking blocks, which must be sent back as they came
            text="".join(b.text for b in blocks if b.type == "text"),
            tool_calls=[
                ToolCall(b.id, b.name, dict(b.input)) for b in blocks if b.type == "tool_use"
            ],
            stop_reason=message.stop_reason or "end_turn",
            usage=Usage(
                input_tokens=message.usage.input_tokens + cache_read + cache_write,
                output_tokens=message.usage.output_tokens,
                cache_read_tokens=cache_read,
            ),
        )


Step = str | list[tuple[str, dict[str, Any]]]
Script = Callable[[str], Generator[Step, list[Any], None]]


class ScriptedLLM:
    """A deterministic stand-in for a model, for offline demos and tests.

    ``script`` is a generator function that plays the part of the model. It is
    called with the task text. Each ``yield`` is one model turn: either a list of
    ``(tool_name, arguments)`` calls, or a string, which is the final answer.
    After yielding calls, the script is sent back their decoded results::

        def script(task):
            (hosts,) = yield [("list_hosts", {})]
            yield f"Found {len(hosts)} hosts."

    The script is replayed from the transcript on every turn, so it keeps no
    state between calls and one instance can serve any number of conversations.
    That requires the script to be deterministic: same results in, same turns out.
    """

    def __init__(self, script: Script) -> None:
        self._script = script

    def complete(
        self, *, system: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]]
    ) -> LLMResponse:
        step = play(self._script, messages)
        if isinstance(step, str):
            return LLMResponse([{"type": "text", "text": step}], step, [], "end_turn")
        if not step:
            raise ValueError(
                "A script yielded an empty list of tool calls; yield an answer instead"
            )
        turn = sum(1 for message in messages if message["role"] == "assistant")
        calls = [ToolCall(f"call_{turn}_{i}", name, args) for i, (name, args) in enumerate(step)]
        content = [
            {"type": "tool_use", "id": c.id, "name": c.name, "input": c.input} for c in calls
        ]
        return LLMResponse(content, "", calls, "tool_use")


def play(script: Script, messages: list[dict[str, Any]]) -> Step:
    """Replay ``script`` against a transcript and return the turn it takes next."""
    turns = script(_text_of(messages[0]))
    try:
        step = next(turns)
        for message in messages[1:]:
            if message["role"] == "user":
                step = turns.send(_tool_outputs(message))
    except StopIteration:
        step = "Done."
    return step


def _text_of(message: dict[str, Any]) -> str:
    content = message["content"]
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if block.get("type") == "text")


def _tool_outputs(message: dict[str, Any]) -> list[Any]:
    """Decode the tool results in a user message back into Python values."""
    outputs: list[Any] = []
    content = message["content"]
    for block in [] if isinstance(content, str) else content:
        if block.get("type") != "tool_result":
            continue
        try:
            outputs.append(json.loads(block["content"]))
        except (TypeError, ValueError):
            outputs.append(block["content"])
    return outputs
