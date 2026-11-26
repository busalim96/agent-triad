"""Shared toolbox: plain Python functions become tools any agent can call.

Register a function with ``@toolbox.register`` and its signature, type hints and
docstring become the JSON schema the model sees. A tool that declares a ``ctx``
parameter receives a :class:`ToolContext`, which is hidden from the model and
gives the tool the shared board and the identity of the agent calling it.
"""

from __future__ import annotations

import inspect
import json
import types
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    TypeVar,
    Union,
    get_args,
    get_origin,
    get_type_hints,
    overload,
)

if TYPE_CHECKING:
    from .board import Blackboard
    from .team import Team

MAX_RESULT_CHARS = 8_000  # stops one noisy tool from flooding an agent's context

F = TypeVar("F", bound=Callable[..., Any])

_JSON_TYPES: dict[Any, str] = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


@dataclass(frozen=True)
class ToolContext:
    """Who is calling a tool, and the team they are calling it from."""

    agent: str
    team: Team
    depth: int = 0

    @property
    def board(self) -> Blackboard:
        return self.team.board


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Any]
    side_effect: bool = False  # changes the outside world, so it goes through Team.approve
    wants_ctx: bool = False

    def spec(self) -> dict[str, Any]:
        """The tool definition sent to the model."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }


@dataclass(frozen=True)
class ToolResult:
    content: str
    is_error: bool = False


class ToolRegistry:
    """A named set of tools. Build one shared toolbox, then give each agent a ``view``."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"A tool named {tool.name!r} is already registered")
        self._tools[tool.name] = tool

    @overload
    def register(self, fn: F) -> F: ...

    @overload
    def register(
        self, *, name: str | None = None, side_effect: bool = False
    ) -> Callable[[F], F]: ...

    def register(
        self, fn: F | None = None, *, name: str | None = None, side_effect: bool = False
    ) -> F | Callable[[F], F]:
        """Decorator. Use bare, or as ``@toolbox.register(side_effect=True)``."""

        def decorate(func: F) -> F:
            self.add(make_tool(func, name=name, side_effect=side_effect))
            return func

        return decorate(fn) if fn is not None else decorate

    def view(self, names: Iterable[str]) -> ToolRegistry:
        """A registry holding only ``names``. This is how a role is granted its tools."""
        names = list(dict.fromkeys(names))  # keep order, drop repeats
        unknown = [n for n in names if n not in self._tools]
        if unknown:
            raise KeyError(f"Unknown tool(s): {', '.join(unknown)}")
        return ToolRegistry(self._tools[n] for n in names)

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def execute(self, name: str, args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        """Run a tool. Failures come back as error results so the model can recover."""
        tool = self._tools.get(name)
        if tool is None:
            known = ", ".join(self._tools) or "none"
            return ToolResult(f"Unknown tool {name!r}. Available tools: {known}.", is_error=True)
        args, problems = _validate(args, tool.input_schema)
        if problems:
            return ToolResult(
                f"Invalid arguments for {name}: {'; '.join(problems)}.", is_error=True
            )
        if tool.side_effect:
            try:
                approved = ctx.team.approve(ctx.agent, name, args)
            except Exception:  # a broken policy must never let an action through
                approved = False
            if not approved:
                return ToolResult(
                    f"{name} was blocked by the approval policy and did not run. Do not repeat "
                    "the same call. Adjust the action if that still serves the mission, and "
                    "say in your reply what was blocked.",
                    is_error=True,
                )
        try:
            output = tool.fn(**args, ctx=ctx) if tool.wants_ctx else tool.fn(**args)
        except Exception as exc:  # every failure is reported to the model, never raised
            return ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)
        return ToolResult(_render(output))

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools


def make_tool(
    fn: Callable[..., Any], *, name: str | None = None, side_effect: bool = False
) -> Tool:
    """Build a :class:`Tool` from a function's signature, type hints and docstring."""
    if inspect.iscoroutinefunction(fn):
        raise TypeError(
            f"Tool {fn.__name__!r} is async, but tools are called synchronously. "
            "Register a regular function (it can call asyncio.run itself)."
        )
    summary, arg_docs = _parse_doc(inspect.getdoc(fn) or "")
    hints = get_type_hints(fn, localns={"ToolContext": ToolContext})
    properties: dict[str, Any] = {}
    required: list[str] = []
    wants_ctx = False
    for param in inspect.signature(fn).parameters.values():
        if param.name == "ctx":
            wants_ctx = True
            continue
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue  # *args and **kwargs have no schema
        schema = _schema_for(hints.get(param.name, Any))
        if param.name in arg_docs:
            schema["description"] = arg_docs[param.name]
        properties[param.name] = schema
        if param.default is inspect.Parameter.empty:
            required.append(param.name)
    return Tool(
        name=name or fn.__name__,
        description=summary or fn.__name__.replace("_", " "),
        input_schema={"type": "object", "properties": properties, "required": required},
        fn=fn,
        side_effect=side_effect,
        wants_ctx=wants_ctx,
    )


def _schema_for(tp: Any) -> dict[str, Any]:
    """Map a Python type hint to a JSON schema fragment."""
    origin = get_origin(tp)
    if origin is Literal:
        choices = list(get_args(tp))
        schema: dict[str, Any] = {"enum": choices}
        if all(isinstance(choice, str) for choice in choices):
            schema["type"] = "string"
        return schema
    if origin in (Union, types.UnionType):
        options = [arg for arg in get_args(tp) if arg is not type(None)]
        if len(options) == 1:
            return _schema_for(options[0])
        return {"anyOf": [_schema_for(option) for option in options]}
    if origin in (list, tuple, set, frozenset):
        args = get_args(tp)
        return {"type": "array", "items": _schema_for(args[0])} if args else {"type": "array"}
    if origin is dict:
        return {"type": "object"}
    if tp is Any:
        return {}  # any JSON value
    return {"type": _JSON_TYPES.get(tp, "string")}


def _validate(args: dict[str, Any], schema: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Check a model's arguments against a tool's schema before the tool runs.

    Returns the arguments (whole-number floats become ints where an integer is
    expected) and a list of problems written for the model to act on.
    """
    properties: dict[str, Any] = schema.get("properties", {})
    problems = [
        f"missing required argument '{k}'" for k in schema.get("required", []) if k not in args
    ]
    unexpected = [k for k in args if k not in properties]
    if unexpected:
        allowed = ", ".join(properties) or "none"
        problems.append(
            f"unexpected argument(s) {', '.join(map(repr, unexpected))} (allowed: {allowed})"
        )
    required = schema.get("required", [])
    checked = dict(args)
    for key, value in args.items():
        if value is None and key in properties and key not in required:
            del checked[key]  # a null for an optional argument means "use the default"
        elif key in properties:
            checked[key], problem = _fit(value, properties[key])
            if problem:
                problems.append(f"'{key}' {problem}")
    return checked, problems


def _fit(value: Any, schema: dict[str, Any]) -> tuple[Any, str | None]:
    """Fit one value to a schema fragment. Returns (value, problem or None)."""
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            fitted, problem = _fit(value, option)
            if problem is None:
                return fitted, None
        return value, f"does not match any allowed type, got {json.dumps(value, default=str)}"
    if "enum" in schema and value not in schema["enum"]:
        return (
            value,
            f"must be one of {json.dumps(schema['enum'])}, got {json.dumps(value, default=str)}",
        )
    kind = schema.get("type")
    if kind == "integer" and isinstance(value, float) and value.is_integer():
        value = int(value)
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    matches = {
        None: True,
        "string": isinstance(value, str),
        "integer": is_number and isinstance(value, int),
        "number": is_number,
        "boolean": isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
    }
    if not matches[kind]:
        article = "an" if kind in ("integer", "array", "object") else "a"
        return value, f"must be {article} {kind}, got {json.dumps(value, default=str)}"
    if kind == "array" and "items" in schema:
        for index, item in enumerate(value):
            value[index], problem = _fit(item, schema["items"])
            if problem:
                return value, f"item {index} {problem}"
    return value, None


def _parse_doc(doc: str) -> tuple[str, dict[str, str]]:
    """Split a Google-style docstring into (summary, {parameter: description})."""
    head, _, tail = doc.partition("Args:")
    params: dict[str, str] = {}
    current: str | None = None
    for line in tail.splitlines():
        text = line.strip()
        if not text:
            continue
        name, colon, description = text.partition(":")
        if colon and name.isidentifier():
            current = name
            params[current] = description.strip()
        elif current:
            params[current] += " " + text  # continuation of the previous parameter
    return " ".join(head.split()), params


def _render(value: Any) -> str:
    """Serialise a tool's return value for the model, capped in length."""
    if value is None:
        return "(no output)"
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) > MAX_RESULT_CHARS:
        dropped = len(text) - MAX_RESULT_CHARS
        text = f"{text[:MAX_RESULT_CHARS]}… [truncated {dropped} characters]"
    return text or "(no output)"
