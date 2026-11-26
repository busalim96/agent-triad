"""Run events, and a console tracer for watching the team work."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Event:
    """One thing that happened during a mission.

    ``kind`` is one of ``start``, ``thought``, ``tool_call``, ``tool_result`` or
    ``done``. ``depth`` is 0 for the lead agent and grows with each delegation.
    """

    kind: str
    agent: str
    depth: int
    data: dict[str, Any]


class ConsoleTracer:
    """Prints a live, indented timeline of a mission. Pass an instance as ``on_event``."""

    _PALETTE = (36, 35, 33, 32, 34)  # ANSI cyan, magenta, yellow, green, blue

    def __init__(self, *, width: int = 96, color: bool | None = None) -> None:
        self.width = width
        if color is None:
            color = sys.stdout.isatty() and "NO_COLOR" not in os.environ
        self.color = color
        self._colors: dict[str, int] = {}

    def __call__(self, event: Event) -> None:
        line = self._format(event)
        if line:
            print(f"{'  ' * event.depth}{self._name(event.agent)} {line}")

    def _format(self, event: Event) -> str | None:
        data = event.data
        if event.kind == "start":
            return f"▶ {self._clip(data['task'])}" if event.depth == 0 else None
        if event.kind == "thought":
            return f"… {self._clip(data['text'])}"
        if event.kind == "tool_call":
            args = data["input"]
            if data["tool"] == "ask_agent":
                return f"→ {args.get('agent')}: {self._clip(args.get('request', ''))}"
            shown = ", ".join(f"{k}={json.dumps(v, default=str)}" for k, v in args.items())
            return f"· {data['tool']}({self._clip(shown)})"
        if event.kind == "tool_result":
            if data["is_error"]:
                return f"  ✗ {self._clip(data['output'])}"
            # A teammate's reply is already shown by that teammate's own "done" line.
            return None if data["tool"] == "ask_agent" else f"  ↳ {self._clip(data['output'])}"
        if event.kind == "done":
            return f"✔ {self._clip(data['text'])}"
        return None

    def _clip(self, text: Any) -> str:
        flat = " ".join(str(text).split())
        return flat if len(flat) <= self.width else flat[: self.width - 1] + "…"

    def _name(self, agent: str) -> str:
        if not self.color:
            return agent
        code = self._colors.setdefault(agent, self._PALETTE[len(self._colors) % len(self._PALETTE)])
        return f"\033[1;{code}m{agent}\033[0m"
