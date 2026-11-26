"""The blackboard: shared memory that every agent on the team reads and writes.

Agents never see each other's conversations. What they share is this board, so
data moves between them by key instead of being pasted from message to message.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from .tools import Tool, ToolContext, make_tool


@dataclass(frozen=True)
class Entry:
    key: str
    value: Any
    author: str


class Blackboard:
    def __init__(self) -> None:
        self._entries: dict[str, Entry] = {}
        self._lock = threading.Lock()
        self.history: list[Entry] = []  # every write, in order: the audit trail

    def write(self, key: str, value: Any, *, author: str) -> None:
        entry = Entry(key, value, author)
        with self._lock:
            self._entries[key] = entry
            self.history.append(entry)

    def read(self, key: str) -> Any:
        with self._lock:
            entry = self._entries.get(key)
        if entry is None:
            known = ", ".join(self.keys()) or "none yet"
            raise LookupError(f"No board entry {key!r}. Existing keys: {known}.")
        return entry.value

    def keys(self, prefix: str = "") -> list[str]:
        with self._lock:
            return sorted(key for key in self._entries if key.startswith(prefix))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {key: entry.value for key, entry in sorted(self._entries.items())}


# The three tools below are given to every agent on a team automatically.


def board_keys(prefix: str = "", *, ctx: ToolContext) -> list[str]:
    """List the keys on the team's shared board.

    Args:
        prefix: Only return keys that start with this, for example "obs/". Leave empty for all.
    """
    return ctx.board.keys(prefix)


def board_read(key: str, *, ctx: ToolContext) -> Any:
    """Read one entry from the team's shared board.

    Args:
        key: The exact key, as returned by board_keys.
    """
    return ctx.board.read(key)


def board_write(key: str, value: Any, *, ctx: ToolContext) -> str:
    """Save a value to the team's shared board so teammates can use it.

    Args:
        key: A slash-separated path such as "obs/db-01/disk_pct".
        value: Any JSON value: a number, string, list or object.
    """
    ctx.board.write(key, value, author=ctx.agent)
    return f"Saved {key}"


BOARD_TOOLS: tuple[Tool, ...] = tuple(make_tool(fn) for fn in (board_keys, board_read, board_write))
