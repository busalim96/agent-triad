"""One agent: a role prompt, a model, a toolset, and the loop that drives them."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Literal

from .llm import LLM, Usage
from .tools import ToolContext, ToolRegistry

_STOP_HINTS = {
    "max_tokens": "its output was cut off; raise max_tokens on the model backend",
    "model_context_window_exceeded": "its context window is full; shorten the task or tool results",
    "refusal": "the model declined the request",
}


class AgentError(RuntimeError):
    """An agent's turn ended without a usable answer."""


@dataclass(frozen=True)
class AgentResult:
    agent: str
    text: str
    status: Literal["done", "step_limit"]
    steps: int
    usage: Usage


@dataclass(frozen=True)
class Agent:
    name: str
    role: str  # one line, shown to teammates so they know what to ask this agent for
    instructions: str  # the system prompt
    llm: LLM
    tools: ToolRegistry = field(default_factory=ToolRegistry)
    peers: tuple[str, ...] = ()  # teammates this agent is allowed to message
    max_steps: int = 12  # model turns per task, so a confused agent cannot loop forever

    def run(self, task: str, ctx: ToolContext) -> AgentResult:
        """Work on ``task`` until the model gives a final answer or the step budget runs out."""
        emit = partial(ctx.team.emit, agent=self.name, depth=ctx.depth)
        messages: list[dict[str, Any]] = [{"role": "user", "content": task}]
        usage = Usage()
        last_text = ""

        for step in range(1, self.max_steps + 1):
            reply = self.llm.complete(
                system=self.instructions, messages=messages, tools=self.tools.specs()
            )
            usage += reply.usage
            ctx.team.add_usage(reply.usage)  # counted per call, so a later failure loses nothing
            last_text = reply.text or last_text

            if reply.stop_reason == "tool_use" and not reply.tool_calls:
                raise AgentError(
                    f"{self.name} asked for a tool this runtime cannot run "
                    "(the reply had stop_reason='tool_use' but no client tool call)."
                )
            if reply.stop_reason == "tool_use":
                if reply.text:
                    emit("thought", text=reply.text)
                messages.append({"role": "assistant", "content": reply.content})
                results = []
                for call in reply.tool_calls:
                    emit("tool_call", tool=call.name, input=call.input)
                    result = self.tools.execute(call.name, call.input, ctx)
                    emit(
                        "tool_result",
                        tool=call.name,
                        output=result.content,
                        is_error=result.is_error,
                    )
                    results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": call.id,
                            "content": result.content,
                            "is_error": result.is_error,
                        }
                    )
                # Tool results go back alone. Text added after them teaches the
                # model to end its turn early.
                messages.append({"role": "user", "content": results})
            elif reply.stop_reason == "pause_turn":
                # A server-side tool loop paused. Send it back unchanged to continue.
                messages.append({"role": "assistant", "content": reply.content})
            elif reply.stop_reason in ("end_turn", "stop_sequence") and reply.text.strip():
                return AgentResult(self.name, reply.text, "done", step, usage)
            else:
                hint = _STOP_HINTS.get(reply.stop_reason, "it returned an empty reply")
                raise AgentError(
                    f"{self.name} stopped without an answer "
                    f"(stop_reason={reply.stop_reason!r}): {hint}."
                )

        note = f"[{self.name} hit its {self.max_steps}-step limit before finishing]"
        return AgentResult(
            self.name, f"{note} {last_text}".strip(), "step_limit", self.max_steps, usage
        )
