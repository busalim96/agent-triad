"""Behavioural tests. Everything runs offline against scripted models."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Literal

import pytest

from agent_triad import (
    Agent,
    AgentError,
    AnthropicLLM,
    LLMResponse,
    ScriptedLLM,
    Team,
    ToolCall,
    ToolContext,
    ToolRegistry,
    Usage,
    build_team,
)
from agent_triad.tools import make_tool


def scripted(*steps: Any) -> ScriptedLLM:
    """A model that plays back fixed turns, whatever the tools return."""

    def script(task: str):
        yield from steps

    return ScriptedLLM(script)


def agent(name: str, llm: Any, **settings: Any) -> Agent:
    return Agent(
        name=name, role=f"the {name}", instructions=f"You are {name}.", llm=llm, **settings
    )


# --- tools ------------------------------------------------------------------------------------


def test_schema_comes_from_signature_and_docstring() -> None:
    def scale(
        host: str, replicas: int = 2, mode: Literal["fast", "safe"] = "safe", *, ctx: ToolContext
    ) -> str:
        """Scale a service.

        Args:
            host: Which host to scale.
            replicas: Target replica count,
                between 1 and 10.
        """
        return "ok"

    tool = make_tool(scale, side_effect=True)

    assert tool.description == "Scale a service."
    assert tool.wants_ctx and tool.side_effect
    assert tool.input_schema == {
        "type": "object",
        "properties": {
            "host": {"type": "string", "description": "Which host to scale."},
            "replicas": {
                "type": "integer",
                "description": "Target replica count, between 1 and 10.",
            },
            "mode": {"type": "string", "enum": ["fast", "safe"]},
        },
        "required": ["host"],  # ctx is hidden from the model
    }


def test_tool_failures_are_returned_to_the_model_not_raised() -> None:
    toolbox = ToolRegistry()

    @toolbox.register
    def divide(a: float, b: float) -> float:
        """Divide a by b."""
        return a / b

    team = Team([agent("solo", scripted("done"), tools=toolbox)], lead="solo")
    ctx = ToolContext(agent="solo", team=team)
    tools = team.agents["solo"].tools

    assert tools.execute("divide", {"a": 6, "b": 3}, ctx).content == "2.0"
    assert tools.execute("divide", {"a": 1, "b": 0}, ctx).is_error
    assert tools.execute("divide", {"a": 1}, ctx).is_error  # missing argument
    assert "Unknown tool" in tools.execute("nope", {}, ctx).content


def test_a_tool_can_be_shared_between_roles() -> None:
    toolbox = ToolRegistry()

    @toolbox.register
    def clock() -> str:
        """Current time."""
        return "12:00"

    grants = {"tracker": ["clock"], "commander": ["clock"]}
    team = build_team(scripted("done"), toolbox, grants)

    assert "clock" in team.agents["tracker"].tools
    assert "clock" in team.agents["commander"].tools
    assert "clock" not in team.agents["predictor"].tools
    with pytest.raises(KeyError):
        build_team(scripted("done"), toolbox, {"tracker": ["missing_tool"]})


def test_arguments_are_checked_against_the_schema_before_the_tool_runs() -> None:
    calls: list[tuple[Any, ...]] = []
    toolbox = ToolRegistry()

    @toolbox.register
    def resize(host: str, replicas: int, mode: Literal["fast", "safe"] = "safe") -> str:
        """Resize a service."""
        calls.append((host, replicas, mode))
        return "ok"

    team = Team([agent("solo", scripted("done"), tools=toolbox)], lead="solo")
    ctx = ToolContext(agent="solo", team=team)

    def run(**args: Any) -> str:
        return team.agents["solo"].tools.execute("resize", args, ctx).content

    assert run(host="db-01", replicas="three") == (
        "Invalid arguments for resize: 'replicas' must be an integer, got \"three\"."
    )
    assert "missing required argument 'replicas'" in run(host="db-01")
    assert "unexpected argument(s) 'size' (allowed: host, replicas, mode)" in run(
        host="db-01", replicas=2, size=9
    )
    assert '\'mode\' must be one of ["fast", "safe"]' in run(host="db-01", replicas=2, mode="yolo")
    assert "'replicas' must be an integer, got true" in run(host="db-01", replicas=True)
    assert calls == []  # nothing above reached the function

    assert run(host="db-01", replicas=3.0, mode=None) == "ok"  # 3.0 is 3; null means default
    assert calls == [("db-01", 3, "safe")]


def test_async_tools_are_rejected_at_registration() -> None:
    toolbox = ToolRegistry()

    async def fetch(url: str) -> str:
        """Fetch a page."""
        return url

    with pytest.raises(TypeError, match="async"):
        toolbox.register(fetch)


def test_reserved_tool_names_and_missing_backends_fail_fast() -> None:
    toolbox = ToolRegistry()

    @toolbox.register
    def board_read(key: str) -> str:
        """Clashes with the team's built-in tool."""
        return key

    with pytest.raises(ValueError, match="reserved"):
        build_team(scripted("x"), toolbox, {"tracker": ["board_read"]})
    with pytest.raises(ValueError, match="predictor, commander"):
        build_team({"tracker": scripted("x")}, ToolRegistry(), grants={})


# --- teamwork ---------------------------------------------------------------------------------


def test_agents_message_each_other_and_share_the_board() -> None:
    """commander -> predictor -> tracker, with data handed over through the board."""
    tracker = scripted(
        [("board_write", {"key": "obs/temp", "value": [20, 22, 24]})], "saved obs/temp"
    )

    def predictor_script(task: str):
        yield [("ask_agent", {"agent": "tracker", "request": "record the temperature"})]
        (series,) = yield [("board_read", {"key": "obs/temp"})]
        yield f"next reading: {series[-1] + (series[-1] - series[-2])}"

    def commander_script(task: str):
        (forecast,) = yield [("ask_agent", {"agent": "predictor", "request": "forecast temp"})]
        yield f"Predictor says {forecast}"

    team = build_team(
        {
            "tracker": tracker,
            "predictor": ScriptedLLM(predictor_script),
            "commander": ScriptedLLM(commander_script),
        },
        ToolRegistry(),
        grants={},
    )
    result = team.run("what happens next?")

    assert result.report == "Predictor says next reading: 26"
    assert result.status == "done"
    assert result.board == {"obs/temp": [20, 22, 24]}
    assert team.board.history[0].author == "tracker"
    depths = {e.agent: e.depth for e in result.events if e.kind == "start"}
    assert depths == {"commander": 0, "predictor": 1, "tracker": 2}


def test_briefing_and_ask_tool_are_limited_to_declared_peers() -> None:
    team = build_team(scripted("done"), ToolRegistry(), grants={})

    assert "ask_agent" not in team.agents["tracker"].tools  # the tracker has no peers
    ask = next(t for t in team.agents["predictor"].tools if t.name == "ask_agent")
    assert ask.input_schema["properties"]["agent"]["enum"] == ["tracker"]
    assert "`tracker`: Collects current observations" in team.agents["commander"].instructions
    with pytest.raises(ValueError, match="not teammates"):
        Team([agent("a", scripted("x"), peers=("ghost",))], lead="a")


def test_delegation_depth_is_capped() -> None:
    """Two agents that keep asking each other are stopped by max_depth, not by the stack."""

    def ping(task: str):
        (reply,) = yield [("ask_agent", {"agent": "b", "request": "ping"})]
        yield f"a heard: {reply}"

    def pong(task: str):
        (reply,) = yield [("ask_agent", {"agent": "a", "request": "pong"})]
        yield f"b heard: {reply}"

    team = Team(
        [agent("a", ScriptedLLM(ping), peers=("b",)), agent("b", ScriptedLLM(pong), peers=("a",))],
        lead="a",
        max_depth=2,
    )
    result = team.run("go")

    assert "depth limit" in result.report
    assert max(e.depth for e in result.events) == 2


def test_step_limit_stops_a_looping_agent() -> None:
    def forever(task: str):
        while True:
            yield [("board_keys", {})]

    team = Team([agent("solo", ScriptedLLM(forever), max_steps=3)], lead="solo")
    result = team.run("loop")

    assert result.status == "step_limit"
    assert "3-step limit" in result.report


def test_approval_policy_gates_side_effect_tools() -> None:
    fired: list[str] = []
    toolbox = ToolRegistry()

    @toolbox.register(side_effect=True)
    def launch(target: str) -> str:
        """Launch something irreversible."""
        fired.append(target)
        return "launched"

    def script(task: str):
        (outcome,) = yield [("launch", {"target": "prod"})]
        yield str(outcome)

    asked: list[tuple[str, str, dict[str, Any]]] = []

    def deny(agent_name: str, tool: str, args: dict[str, Any]) -> bool:
        asked.append((agent_name, tool, args))
        return False

    blocked = Team([agent("solo", ScriptedLLM(script), tools=toolbox)], lead="solo", approve=deny)
    assert "blocked by the approval policy" in blocked.run("go").report
    assert fired == []
    assert asked == [("solo", "launch", {"target": "prod"})]

    allowed = Team([agent("solo", ScriptedLLM(script), tools=toolbox)], lead="solo")
    assert allowed.run("go").report == "launched"
    assert fired == ["prod"]


def test_truncated_or_empty_replies_raise_instead_of_passing_as_answers() -> None:
    class Truncated:
        def complete(self, **_: Any) -> LLMResponse:
            return LLMResponse(
                [{"type": "text", "text": "half an ans"}], "half an ans", [], "max_tokens"
            )

    with pytest.raises(AgentError, match="max_tokens"):
        Team([agent("solo", Truncated())], lead="solo").run("go")
    with pytest.raises(AgentError, match="empty reply"):
        Team([agent("solo", scripted(""))], lead="solo").run("go")


def test_a_failing_teammate_is_reported_to_the_caller() -> None:
    class Broken:
        def complete(self, **_: Any) -> LLMResponse:
            raise ConnectionError("model backend unreachable")

    def lead(task: str):
        (reply,) = yield [("ask_agent", {"agent": "tracker", "request": "status?"})]
        yield f"tracker failed: {reply}"

    llms = {"tracker": Broken(), "predictor": scripted("unused"), "commander": ScriptedLLM(lead)}
    result = build_team(llms, ToolRegistry(), grants={}).run("go")

    assert result.report == "tracker failed: ConnectionError: model backend unreachable"


def test_a_broken_approval_policy_blocks_the_action() -> None:
    fired: list[str] = []
    toolbox = ToolRegistry()

    @toolbox.register(side_effect=True)
    def launch() -> str:
        """Launch something irreversible."""
        fired.append("launched")
        return "launched"

    def broken(agent_name: str, tool: str, args: dict[str, Any]) -> bool:
        raise RuntimeError("policy service is down")

    def script(task: str):
        (outcome,) = yield [("launch", {})]
        yield str(outcome)

    team = Team([agent("solo", ScriptedLLM(script), tools=toolbox)], lead="solo", approve=broken)

    assert "blocked by the approval policy" in team.run("go").report
    assert fired == []


def test_a_broken_event_callback_does_not_stop_the_mission() -> None:
    def broken(event: Any) -> None:
        raise ValueError("log sink is down")

    team = Team([agent("solo", scripted("finished"))], lead="solo", on_event=broken)

    with pytest.warns(RuntimeWarning, match="on_event callback failed"):
        assert team.run("go").report == "finished"


def test_usage_is_counted_even_when_a_teammate_fails() -> None:
    spent = Usage(input_tokens=10, output_tokens=5)

    class Truncated:
        def complete(self, **_: Any) -> LLMResponse:
            return LLMResponse([{"type": "text", "text": "cut"}], "cut", [], "max_tokens", spent)

    class Lead:
        def __init__(self) -> None:
            self.turn = 0

        def complete(self, **_: Any) -> LLMResponse:
            self.turn += 1
            if self.turn == 1:
                call = ToolCall("c1", "ask_agent", {"agent": "tracker", "request": "status?"})
                block = {"type": "tool_use", "id": call.id, "name": call.name, "input": call.input}
                return LLMResponse([block], "", [call], "tool_use", spent)
            return LLMResponse([{"type": "text", "text": "done"}], "done", [], "end_turn", spent)

    llms = {"tracker": Truncated(), "predictor": scripted("unused"), "commander": Lead()}
    result = build_team(llms, ToolRegistry(), grants={}).run("go")

    assert result.usage == Usage(input_tokens=30, output_tokens=15)  # two lead turns + the tracker


def test_a_tool_use_reply_with_no_tool_call_raises() -> None:
    class Confused:
        def complete(self, **_: Any) -> LLMResponse:
            return LLMResponse([{"type": "text", "text": "hm"}], "hm", [], "tool_use")

    with pytest.raises(AgentError, match="no client tool call"):
        Team([agent("solo", Confused())], lead="solo").run("go")


def test_one_scripted_model_can_serve_nested_conversations() -> None:
    """Scripts are replayed from the transcript, so one instance is safe to share."""

    def echo(task: str):
        if "leaf" in task:
            yield "leaf done"
            return
        (reply,) = yield [("ask_agent", {"agent": "b", "request": "you are the leaf"})]
        yield f"got: {reply}"

    shared = ScriptedLLM(echo)
    team = Team([agent("a", shared, peers=("b",)), agent("b", shared)], lead="a")

    assert team.run("start").report == "got: leaf done"
    assert team.run("start").report == "got: leaf done"  # and it can run again


# --- model backend ----------------------------------------------------------------------------


def test_anthropic_backend_round_trips_through_the_real_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run an agent on the real SDK client against a local stand-in for the Messages API.

    This checks the wire format in both directions: what the loop sends, and how the
    backend reads what comes back, including thinking blocks and parallel tool calls.
    """
    anthropic = pytest.importorskip("anthropic")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    thinking = {"type": "thinking", "thinking": "Write first, then read.", "signature": "c2ln"}
    replies = [
        {
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 100, "output_tokens": 20},
            "content": [
                thinking,
                {"type": "text", "text": "Using the board."},
                {
                    "type": "tool_use",
                    "id": "toolu_01",
                    "name": "board_write",
                    "input": {"key": "k", "value": [1, 2]},
                },
                {
                    "type": "tool_use",
                    "id": "toolu_02",
                    "name": "board_read",
                    "input": {"key": "missing"},
                },
            ],
        },
        {
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 60,
                "output_tokens": 10,
                "cache_read_input_tokens": 90,
                "cache_creation_input_tokens": 10,
            },
            "content": [{"type": "text", "text": "All done."}],
        },
    ]
    requests: list[dict[str, Any]] = []

    class FakeMessagesAPI(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            envelope = {"id": "msg_1", "type": "message", "role": "assistant", "model": "m"}
            body = json.dumps({**envelope, "stop_sequence": None, **replies[len(requests) - 1]})
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body.encode())))
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), FakeMessagesAPI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = anthropic.Anthropic(
            api_key="test", base_url=f"http://127.0.0.1:{server.server_port}", max_retries=0
        )
        llm = AnthropicLLM("claude-haiku-5-5", client=client)
        result = Team([agent("solo", llm)], lead="solo").run("go")
    finally:
        server.shutdown()
        server.server_close()

    first, second = requests
    assert first["model"] == "claude-haiku-5-5"
    assert first["cache_control"] == {"type": "ephemeral"}
    assert [tool["name"] for tool in first["tools"]] == ["board_keys", "board_read", "board_write"]

    _, assistant_turn, tool_results = second["messages"]
    assert assistant_turn["content"][0] == thinking  # thinking goes back exactly as it came
    assert tool_results["content"] == [
        {"type": "tool_result", "tool_use_id": "toolu_01", "content": "Saved k", "is_error": False},
        {
            "type": "tool_result",
            "tool_use_id": "toolu_02",
            "content": "LookupError: No board entry 'missing'. Existing keys: k.",
            "is_error": True,
        },
    ]

    assert result.report == "All done."
    assert result.board == {"k": [1, 2]}
    assert result.usage == Usage(input_tokens=260, output_tokens=30, cache_read_tokens=90)
