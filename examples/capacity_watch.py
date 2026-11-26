"""Capacity Watch: the triad keeps a database fleet from running out of disk.

    python examples/capacity_watch.py              # offline: scripted stand-ins, no API key
    python examples/capacity_watch.py --mock-api   # the real SDK client against a local mock API
    python examples/capacity_watch.py --live       # real models (needs ANTHROPIC_API_KEY)

The world here is simulated. To point the team at your own problem, replace the
tools in this file with ones that read your systems and take your actions.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Generator, Mapping
from typing import Any, Literal

from agent_triad import (
    AnthropicLLM,
    ConsoleTracer,
    MissionResult,
    ScriptedLLM,
    Team,
    ToolContext,
    ToolRegistry,
    build_team,
)
from agent_triad.llm import LLM, Step

MISSION = (
    "Disk-usage alerts are firing on the database fleet. Work out which hosts will pass 90% "
    "disk within the next 48 hours, and take the least disruptive action that prevents an "
    "outage on each of them."
)

# Which role may call which domain tool. `list_hosts` is shared by two roles.
GRANTS = {
    "tracker": ["list_hosts", "sample_disk_usage"],
    "predictor": ["forecast_linear"],
    "commander": ["list_hosts", "dispatch_action"],
}


# --- 1. A simulated world -------------------------------------------------------------------


def _readings(start: float, rate: float, hours: int = 24) -> list[float]:
    """Hourly disk-usage percentages with a little deterministic jitter."""
    return [round(start + rate * h + 0.4 * math.sin(h * 1.7), 1) for h in range(hours)]


FLEET = {
    "db-01": _readings(62.0, 1.05),  # filling fast
    "db-02": _readings(41.0, 0.02),  # flat
    "db-03": _readings(68.0, 0.42),  # filling slowly
}


# --- 2. The shared toolbox --------------------------------------------------------------------

toolbox = ToolRegistry()


@toolbox.register
def list_hosts() -> list[str]:
    """List every host in the database fleet."""
    return sorted(FLEET)


@toolbox.register
def sample_disk_usage(host: str, hours: int = 24, *, ctx: ToolContext) -> dict[str, Any]:
    """Read a host's recent hourly disk usage and record the series on the shared board.

    Args:
        host: Host name, as returned by list_hosts.
        hours: How many of the most recent hourly readings to take, up to 24.
    """
    if host not in FLEET:
        raise ValueError(f"Unknown host {host!r}. Known hosts: {', '.join(sorted(FLEET))}.")
    series = FLEET[host][-hours:]
    key = f"obs/{host}/disk_pct"
    ctx.board.write(key, series, author=ctx.agent)
    return {"host": host, "board_key": key, "readings": len(series), "latest_pct": series[-1]}


@toolbox.register
def forecast_linear(board_key: str, threshold: float = 90.0, *, ctx: ToolContext) -> dict[str, Any]:
    """Fit a straight line to an hourly series on the board and estimate a threshold crossing.

    Saves the forecast to the board under "forecast/..." and returns it. r2 is the share of
    variance the line explains (1.0 is a perfect fit), so treat a low r2 as a weak forecast.
    hours_to_threshold is null when the series is not rising.

    Args:
        board_key: Key of a recorded series, for example "obs/db-01/disk_pct".
        threshold: The level to forecast against, in the same unit as the series.
    """
    series = ctx.board.read(board_key)
    n = len(series)
    if n < 3:
        raise ValueError("Need at least 3 readings to fit a trend. Ask the tracker for more.")
    mean_x, mean_y = (n - 1) / 2, sum(series) / n
    sxx = sum((x - mean_x) ** 2 for x in range(n))
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(series))
    syy = sum((y - mean_y) ** 2 for y in series)
    slope = sxy / sxx
    latest = series[-1]
    hours: float | None
    if latest >= threshold:
        hours = 0.0
    elif slope > 0:
        hours = round((threshold - latest) / slope, 1)
    else:
        hours = None
    forecast = {
        "source": board_key,
        "latest": latest,
        "slope_per_hour": round(slope, 3),
        "r2": round(sxy * sxy / (sxx * syy), 3) if syy else 1.0,
        "threshold": threshold,
        "hours_to_threshold": hours,
    }
    key = "forecast/" + board_key.removeprefix("obs/")
    ctx.board.write(key, forecast, author=ctx.agent)
    return {"board_key": key, **forecast}


Action = Literal["purge_logs", "expand_volume", "page_oncall"]


@toolbox.register(side_effect=True)
def dispatch_action(action: Action, host: str, reason: str, *, ctx: ToolContext) -> dict[str, Any]:
    """Carry out a remediation on a host. In this demo the action is simulated and recorded.

    purge_logs frees roughly 10 points of disk with no downtime. expand_volume adds 50% capacity
    but pauses writes for about a minute. page_oncall wakes a human and changes nothing by itself.

    Args:
        action: The remediation to run.
        host: The host to run it on.
        reason: One sentence on why, for the audit trail.
    """
    if host not in FLEET:
        raise ValueError(f"Unknown host {host!r}. Known hosts: {', '.join(sorted(FLEET))}.")
    record = {"action": action, "host": host, "reason": reason, "status": "simulated"}
    ctx.board.write(f"actions/{host}", record, author=ctx.agent)
    return record


# --- 3. Offline stand-ins for the models ------------------------------------------------------
# Each script plays one agent's model: it yields tool calls, receives their results, and ends
# with a final answer. With --live these are not used and real models decide for themselves.

Turns = Generator[Step, list[Any], None]


def _host(forecast: dict[str, Any]) -> str:
    return str(forecast["source"]).split("/")[1]


def tracker_script(task: str) -> Turns:
    (hosts,) = yield [("list_hosts", {})]
    samples = yield [("sample_disk_usage", {"host": host}) for host in hosts]
    yield "Recorded 24 hourly disk readings per host: " + "; ".join(
        f"{s['host']} is at {s['latest_pct']}% ({s['board_key']})" for s in samples
    )


def predictor_script(task: str) -> Turns:
    (keys,) = yield [("board_keys", {"prefix": "obs/"})]
    forecasts = yield [("forecast_linear", {"board_key": key}) for key in keys]
    lines = []
    for f in forecasts:
        eta = f["hours_to_threshold"]
        when = "is not rising" if eta is None else f"reaches 90% in about {eta:g}h"
        lines.append(
            f"{_host(f)} {when} ({f['slope_per_hour']:+.2f} pts/h, r2 {f['r2']}), "
            f"saved at {f['board_key']}"
        )
    yield "Linear forecasts from 24h of readings: " + "; ".join(lines)


def commander_script(task: str) -> Turns:
    track = "Sample the last 24 hours of disk usage for every host and record each series."
    predict = "For every series under obs/, forecast when disk usage crosses 90% and save it."
    yield [("ask_agent", {"agent": "tracker", "request": track})]
    yield [("ask_agent", {"agent": "predictor", "request": predict})]

    # Decide from the board, not from the teammates' prose.
    (keys,) = yield [("board_keys", {"prefix": "forecast/"})]
    forecasts = yield [("board_read", {"key": key}) for key in keys]
    at_risk = [f for f in forecasts if (eta := f["hours_to_threshold"]) is not None and eta <= 48]

    plan = []
    for f in at_risk:
        eta = f["hours_to_threshold"]
        # Inside six hours a log purge does not buy enough time, so add capacity instead.
        action = "expand_volume" if eta <= 6 else "purge_logs"
        reason = f"Forecast to reach 90% disk in {eta:g}h."
        plan.append({"action": action, "host": _host(f), "reason": reason})
    if plan:
        yield [("dispatch_action", step) for step in plan]

    levels = ", ".join(f"{_host(f)} at {f['latest']}%" for f in forecasts)
    outlook = "; ".join(f"{_host(f)} passes 90% in ~{f['hours_to_threshold']:g}h" for f in at_risk)
    safe = ", ".join(_host(f) for f in forecasts if f not in at_risk)
    actions = "; ".join(f"{step['action']} on {step['host']}" for step in plan)
    yield "\n".join(
        [
            f"Situation: {levels}.",
            f"Forecast: {outlook or 'no host passes 90% within 48h'}.",
            f"Decision: act on every host inside the 48h window; leave {safe or 'none'} alone.",
            f"Actions taken: {actions or 'none'} (simulated).",
            "Open risks: the trend is a straight-line fit to 24h of data, so re-run after the "
            "actions land to confirm the slope has changed.",
        ]
    )


SCRIPTS = {"tracker": tracker_script, "predictor": predictor_script, "commander": commander_script}


# --- 4. Run the mission -----------------------------------------------------------------------


def make_team(llm: LLM | Mapping[str, LLM], **options: Any) -> Team:
    return build_team(llm, toolbox, GRANTS, **options)


def main(argv: list[str] | None = None) -> MissionResult:
    parser = argparse.ArgumentParser(description="Run the Capacity Watch mission.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="use real models via the Anthropic API")
    mode.add_argument(
        "--mock-api", action="store_true", help="use the real SDK client against a local mock API"
    )
    args = parser.parse_args(argv)

    if args.live:
        result = make_team(AnthropicLLM(), on_event=ConsoleTracer()).run(MISSION)
    elif args.mock_api:
        from agent_triad.testing import MockMessagesAPI

        with MockMessagesAPI(SCRIPTS) as api:
            result = make_team(api.llms(), on_event=ConsoleTracer()).run(MISSION)
            print(f"\nMock API: {len(api.requests)} requests, {len(api.rejected)} rejected")
    else:
        scripted = {role: ScriptedLLM(script) for role, script in SCRIPTS.items()}
        result = make_team(scripted, on_event=ConsoleTracer()).run(MISSION)

    print(f"\n=== Final report ({result.status}) ===\n{result.report}")
    print(f"\nBoard: {', '.join(result.board)}")
    if result.usage.input_tokens:
        usage = result.usage
        print(
            f"Tokens: {usage.input_tokens:,} in ({usage.cache_read_tokens:,} from cache), "
            f"{usage.output_tokens:,} out"
        )
    return result


if __name__ == "__main__":
    main()
