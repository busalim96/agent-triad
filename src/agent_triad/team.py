"""The team runtime: one shared board, shared tools, and agents that can message each other."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

from .agent import Agent, AgentResult
from .board import BOARD_TOOLS, Blackboard
from .llm import Usage
from .tools import Tool, ToolContext, ToolRegistry
from .trace import Event

Approval = Callable[[str, str, dict[str, Any]], bool]
"""``approve(agent, tool, arguments) -> bool``, asked before any side-effect tool runs."""


@dataclass(frozen=True)
class MissionResult:
    report: str  # the lead agent's final answer
    status: str  # "done", or "step_limit" if the lead ran out of steps
    board: dict[str, Any]  # everything the team wrote down
    usage: Usage  # tokens across every agent
    events: list[Event]  # the full timeline, for logging or replay


class Team:
    """Runs a mission with a set of agents.

    The team gives every agent the board tools, gives each agent with ``peers``
    an ``ask_agent`` tool limited to those peers, and appends a short briefing to
    each agent's instructions describing the board and the teammates it can reach.

    The board lives as long as the team, so a second ``run`` sees what the first
    one wrote. Build a new team (or pass a fresh ``board``) for a clean slate.
    """

    def __init__(
        self,
        agents: Iterable[Agent],
        *,
        lead: str,
        board: Blackboard | None = None,
        on_event: Callable[[Event], None] | None = None,
        approve: Approval | None = None,
        max_depth: int = 3,
    ) -> None:
        agents = list(agents)
        roster = {agent.name: agent for agent in agents}
        if len(roster) != len(agents):
            raise ValueError("Agent names must be unique")
        if lead not in roster:
            raise ValueError(f"Lead {lead!r} is not on the team: {', '.join(roster)}")
        for agent in agents:
            unknown = [p for p in agent.peers if p not in roster or p == agent.name]
            if unknown:
                raise ValueError(f"{agent.name} lists peers that are not teammates: {unknown}")

        self.lead = lead
        self.board = board or Blackboard()
        self.approve: Approval = approve or (lambda agent, tool, args: True)
        self.max_depth = max_depth
        self._on_event = on_event
        self._events: list[Event] = []
        self._usage = Usage()
        self.agents = {
            agent.name: replace(
                agent, instructions=_briefing(agent, roster), tools=self._equip(agent)
            )
            for agent in agents
        }

    def run(self, mission: str) -> MissionResult:
        """Hand the mission to the lead agent and return when the team is finished."""
        self._events, self._usage = [], Usage()
        result = self._run(self.lead, mission, depth=0)
        return MissionResult(
            report=result.text,
            status=result.status,
            board=self.board.snapshot(),
            usage=self._usage,
            events=list(self._events),
        )

    def emit(self, kind: str, *, agent: str, depth: int, **data: Any) -> None:
        event = Event(kind, agent, depth, data)
        self._events.append(event)
        if self._on_event:
            try:
                self._on_event(event)
            except Exception as exc:  # a broken logger must not stop a mission mid-action
                warnings.warn(f"on_event callback failed: {exc!r}", RuntimeWarning, stacklevel=2)

    def add_usage(self, usage: Usage) -> None:
        self._usage += usage

    def _run(self, name: str, task: str, depth: int) -> AgentResult:
        self.emit("start", agent=name, depth=depth, task=task)
        result = self.agents[name].run(task, ToolContext(agent=name, team=self, depth=depth))
        self.emit("done", agent=name, depth=depth, text=result.text, status=result.status)
        return result

    def _equip(self, agent: Agent) -> ToolRegistry:
        reserved = {tool.name for tool in BOARD_TOOLS} | {"ask_agent"}
        clashes = sorted(reserved & {tool.name for tool in agent.tools})
        if clashes:
            raise ValueError(
                f"{agent.name} has tool(s) named {', '.join(clashes)}, "
                "which are reserved for the team's built-in tools"
            )
        tools = ToolRegistry([*BOARD_TOOLS, *agent.tools])
        if agent.peers:
            tools.add(self._ask_tool(agent))
        return tools

    def _ask_tool(self, sender: Agent) -> Tool:
        def ask_agent(agent: str, request: str, *, ctx: ToolContext) -> str:
            if agent not in sender.peers:
                raise ValueError(f"{sender.name} can only ask: {', '.join(sender.peers)}")
            if not request.strip():
                raise ValueError("The request is empty. Say what you need and what you want back.")
            if ctx.depth >= self.max_depth:
                raise RuntimeError(
                    f"Delegation depth limit ({self.max_depth}) reached. "
                    "Finish the task with what you already have."
                )
            task = f"Request from `{sender.name}`:\n\n{request}"
            return self._run(agent, task, ctx.depth + 1).text

        return Tool(
            name="ask_agent",
            description=(
                "Send a request to a teammate and wait for their reply. The teammate sees only "
                "your request and the shared board, not your conversation, so state the goal, "
                "the scope and what you want back."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "agent": {
                        "type": "string",
                        "enum": list(sender.peers),
                        "description": "Which teammate to ask.",
                    },
                    "request": {
                        "type": "string",
                        "description": "A self-contained request.",
                    },
                },
                "required": ["agent", "request"],
            },
            fn=ask_agent,
            wants_ctx=True,
        )


def _briefing(agent: Agent, roster: dict[str, Agent]) -> str:
    """The agent's own instructions plus what it needs to know about working on this team."""
    lines = [
        agent.instructions.strip(),
        "",
        "## How this team works",
        f"You are `{agent.name}`, one of {len(roster)} autonomous agents working a mission "
        "together. No human is available while the mission runs, so settle open questions "
        "yourself or with a teammate instead of asking for input.",
        "",
        "Every agent reads and writes one shared board with `board_keys`, `board_read` and "
        "`board_write`. Teammates cannot see your conversation, only the board and the messages "
        "you exchange, so keep data on the board and refer to it by key.",
    ]
    if agent.peers:
        lines += ["", "Teammates you can reach with `ask_agent`:"]
        lines += [f"- `{peer}`: {roster[peer].role}" for peer in agent.peers]
    return "\n".join(lines)
