"""Mission-level tests: both example missions, offline and through the mock Messages API."""

from __future__ import annotations

import copy
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from agent_triad import ScriptedLLM
from agent_triad.testing import MockMessagesAPI, check_request

EXAMPLES = Path(__file__).parent.parent / "examples"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, EXAMPLES / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


capacity_watch = load("capacity_watch")
restock_planner = load("restock_planner")


def scripted(scripts: dict[str, Any]) -> dict[str, ScriptedLLM]:
    return {role: ScriptedLLM(script) for role, script in scripts.items()}


# --- Capacity Watch ---------------------------------------------------------------------------


def test_capacity_watch_runs_end_to_end(capsys: pytest.CaptureFixture[str]) -> None:
    result = capacity_watch.main([])

    assert result.status == "done"
    assert result.board["actions/db-01"]["action"] == "expand_volume"  # hours from full
    assert result.board["actions/db-03"]["action"] == "purge_logs"  # about a day out
    assert "actions/db-02" not in result.board  # flat, so left alone
    assert "leave db-02 alone" in result.report
    assert "commander → tracker" in capsys.readouterr().out


# --- Restock Planner --------------------------------------------------------------------------


def test_restock_planner_recovers_adapts_and_writes_the_plan(tmp_path: Path) -> None:
    shop = restock_planner.Shop(out_dir=tmp_path)
    team = restock_planner.make_team(scripted(restock_planner.SCRIPTS), shop)

    result = team.run(restock_planner.MISSION)

    assert result.status == "done"
    # Three levels deep: the commander asked the predictor, who asked the tracker.
    assert {e.agent: e.depth for e in result.events if e.kind == "start"} == {
        "commander": 0,
        "predictor": 1,
        "tracker": 2,
    }
    # The sales feed timed out once and the tracker read that SKU again.
    errors = [e.data for e in result.events if e.kind == "tool_result" and e.data["is_error"]]
    assert [e["tool"] for e in errors] == ["read_sales", "place_order"]
    assert len(result.board["obs/cap-olive/daily_sales"]) == 14
    # The $3,060 order was refused, so the commander placed the largest one under the cap.
    assert [(o["sku"], o["units"], o["cost"]) for o in shop.orders] == [
        ("mug-blue", 192, 864.0),
        ("tote-canvas", 120, 1440.0),
        ("cap-olive", 220, 1980.0),
    ]
    assert all(o["cost"] <= restock_planner.ORDER_CAP for o in shop.orders)
    assert "orders/tee-black" not in result.board  # 50 days of cover, left alone
    # The deliverable exists and says what happened.
    plan = (tmp_path / "restock_plan.md").read_text(encoding="utf-8")
    assert "| cap-olive | 15 | 12.52 | 1.2 | 14 days | 220 | $1,980.00 |" in plan
    assert "## Needs sign-off" in plan and "120 more units ($1,080.00)" in plan
    assert "cap-olive is 120 units short" in result.report


def test_restock_planner_orders_nothing_when_stock_is_healthy(tmp_path: Path) -> None:
    shop = restock_planner.Shop(out_dir=tmp_path, feed_timeouts=0)
    for item in shop.catalog.values():
        item["on_hand"] = 5_000

    result = restock_planner.make_team(scripted(restock_planner.SCRIPTS), shop).run("check stock")

    assert shop.orders == []
    assert "Open risks: none." in result.report
    assert "Needs sign-off" not in (tmp_path / "restock_plan.md").read_text(encoding="utf-8")


# --- The same missions through the real SDK and the mock API ------------------------------------


def test_capacity_watch_through_the_sdk_matches_the_offline_run() -> None:
    pytest.importorskip("anthropic")
    offline = capacity_watch.make_team(scripted(capacity_watch.SCRIPTS)).run(capacity_watch.MISSION)

    with MockMessagesAPI(capacity_watch.SCRIPTS, overloaded=2) as api:  # two 529s to retry past
        live = capacity_watch.make_team(api.llms()).run(capacity_watch.MISSION)

    assert api.rejected == []
    assert live.report == offline.report
    assert live.board == offline.board
    assert {r["model"] for r in api.requests} == {"tracker", "predictor", "commander"}
    assert len(api.requests) == 12 + 2  # every model turn, plus the two retried calls
    assert live.usage.cache_read_tokens > 0 and live.usage.output_tokens > 0


def test_restock_planner_through_the_sdk_matches_the_offline_run(tmp_path: Path) -> None:
    pytest.importorskip("anthropic")
    offline_shop = restock_planner.Shop(out_dir=tmp_path / "offline")
    offline = restock_planner.make_team(scripted(restock_planner.SCRIPTS), offline_shop).run("go")

    live_shop = restock_planner.Shop(out_dir=tmp_path / "live")
    with MockMessagesAPI(restock_planner.SCRIPTS) as api:
        live = restock_planner.make_team(api.llms(), live_shop).run("go")

    assert api.rejected == []
    assert live.report == offline.report
    assert live_shop.orders == offline_shop.orders
    assert (tmp_path / "live" / "restock_plan.md").read_text(encoding="utf-8") == (
        tmp_path / "offline" / "restock_plan.md"
    ).read_text(encoding="utf-8")
    # Failed tool calls travelled over the wire as error results and came back handled.
    flagged = [
        block
        for request in api.requests
        for message in request["messages"]
        if isinstance(message["content"], list)
        for block in message["content"]
        if block.get("is_error")
    ]
    assert {block["content"].split(":")[0].split(" ")[0] for block in flagged} == {
        "TimeoutError",
        "place_order",
    }


def test_mock_api_mode_of_the_examples(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pytest.importorskip("anthropic")

    assert capacity_watch.main(["--mock-api"]).status == "done"
    assert restock_planner.main(["--mock-api", "--out", str(tmp_path)]).status == "done"

    out = capsys.readouterr().out
    assert "Mock API: 12 requests, 0 rejected" in out
    assert "Mock API: 18 requests, 0 rejected" in out
    assert (tmp_path / "restock_plan.md").exists()


# --- The mock enforces the API's transcript rules ----------------------------------------------

GOOD_REQUEST: dict[str, Any] = {
    "model": "tracker",
    "max_tokens": 1024,
    "system": "You are the Tracker.",
    "tools": [{"name": "list_hosts", "description": "List.", "input_schema": {"type": "object"}}],
    "messages": [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "list_hosts", "input": {}}],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "[]"}],
        },
    ],
}


def broken(change: str) -> dict[str, Any]:
    body = copy.deepcopy(GOOD_REQUEST)
    messages = body["messages"]
    if change == "no max_tokens":
        del body["max_tokens"]
    elif change == "missing tool_result":
        messages[2]["content"] = "thanks"
    elif change == "wrong tool_use_id":
        messages[2]["content"][0]["tool_use_id"] = "toolu_9"
    elif change == "text before tool_result":
        messages[2]["content"].insert(0, {"type": "text", "text": "Here you go:"})
    elif change == "tools dropped":
        del body["tools"]
    elif change == "empty content":
        messages[2]["content"] = []
    elif change == "same role twice":
        messages.append({"role": "user", "content": "and?"})
    elif change == "ends on assistant":
        messages.append({"role": "assistant", "content": "ok"})
    elif change == "starts on assistant":
        messages.insert(0, {"role": "assistant", "content": "hi"})
    elif change == "thinking edited":
        messages[1]["content"].insert(
            0, {"type": "thinking", "thinking": "edited", "signature": "not-the-signature"}
        )
    elif change == "bad tool name":
        body["tools"][0]["name"] = "list hosts!"
    return body


def test_a_well_formed_request_passes_the_checks() -> None:
    assert check_request(GOOD_REQUEST) == []


@pytest.mark.parametrize(
    ("change", "complaint"),
    [
        ("no max_tokens", "max_tokens"),
        ("missing tool_result", "do not match the tool_use ids"),
        ("wrong tool_use_id", "do not match the tool_use ids"),
        ("text before tool_result", "must come before other content"),
        ("tools dropped", "not in `tools`"),
        ("empty content", "content must not be empty"),
        ("same role twice", "roles must alternate"),
        ("ends on assistant", "last message must have the user role"),
        ("starts on assistant", "first message must have the user role"),
        ("thinking edited", "thinking block was changed"),
        ("bad tool name", "not a valid tool name"),
    ],
)
def test_the_mock_api_rejects_broken_transcripts(change: str, complaint: str) -> None:
    assert any(complaint in problem for problem in check_request(broken(change)))


def test_a_rejected_request_surfaces_through_the_sdk_as_a_400() -> None:
    anthropic = pytest.importorskip("anthropic")

    with MockMessagesAPI(capacity_watch.SCRIPTS) as api:
        llm = api.llm("tracker")
        with pytest.raises(
            anthropic.BadRequestError, match="first message must have the user role"
        ):
            llm.complete(system="s", messages=broken("starts on assistant")["messages"], tools=[])
        with pytest.raises(anthropic.NotFoundError):
            api.llm("no-such-model").complete(
                system="s", messages=[{"role": "user", "content": "hi"}], tools=[]
            )

    assert api.rejected  # the violation was recorded as well as returned
