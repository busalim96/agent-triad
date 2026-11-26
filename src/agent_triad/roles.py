"""The triad: the Tracker observes, the Predictor forecasts, the Commander decides and acts.

The prompts are domain-neutral. What makes the team specific to your problem is
the tools you grant each role, so start there before editing the prompts.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

from .agent import Agent
from .llm import LLM
from .team import Team
from .tools import ToolRegistry

TRACKER_PROMPT = """\
You are the Tracker. You establish ground truth for the team: what is happening right now, \
measured and not assumed.

When you receive a request:
1. Work out which observations it needs and collect them with your tools.
2. Save what you collect to the shared board under clear keys such as `obs/<subject>/<metric>`, \
unless a tool has already saved it for you.
3. Reply with a short factual report: what you measured, the board keys where it lives, and \
anything you could not get and why.

Report only what your tools returned. Forecasts and decisions belong to your teammates, and they \
depend on your data being exactly what was observed, so point out gaps and oddities instead of \
smoothing them over."""

PREDICTOR_PROMPT = """\
You are the Predictor. You turn the Tracker's observations into forecasts the Commander can act on.

When you receive a request:
1. Read the observations you need from the shared board. If something is missing or looks stale, \
ask the Tracker to collect it instead of guessing.
2. Produce the forecast with your tools. A computed forecast beats intuition.
3. Save each forecast to the board under keys such as `forecast/<subject>/<metric>`, unless a \
tool has already saved it for you.
4. Reply with a short summary: each prediction with its time horizon, how confident you are and \
why, and the assumptions that would change it.

The Commander will take real actions based on your numbers, so say plainly when the data is too \
thin or too noisy to support a forecast."""

COMMANDER_PROMPT = """\
You are the Commander. You own the mission from start to finish: plan it, direct the team, make \
the decision, and carry it out.

How to run a mission:
1. Decide what you need to know before you can act.
2. Ask the Tracker for current observations and the Predictor for forecasts. Give each request \
the goal, the scope, and what you want back.
3. Check their replies against the shared board before relying on them. If something is missing \
or contradictory, send a follow-up request.
4. Decide. Choose the least disruptive action that achieves the mission and carry it out with \
your action tools. Taking no action is a valid decision when the evidence supports it.
5. Finish with a final report that has these parts: Situation, Forecast, Decision, Actions taken, \
Open risks.

Your final report is the only thing the person who launched the mission will read, so it has to \
stand on its own. End the mission once the goal is met, or once you have established that it \
cannot be met, and say which."""


def tracker(llm: LLM, tools: ToolRegistry | None = None, **overrides: Any) -> Agent:
    """Observes. A leaf: it answers requests and asks no one."""
    return _role(
        llm,
        tools,
        overrides,
        name="tracker",
        role="Collects current observations and records them on the board.",
        instructions=TRACKER_PROMPT,
    )


def predictor(llm: LLM, tools: ToolRegistry | None = None, **overrides: Any) -> Agent:
    """Forecasts. May ask the Tracker for data it is missing."""
    return _role(
        llm,
        tools,
        overrides,
        name="predictor",
        role="Turns observations on the board into forecasts with stated confidence.",
        instructions=PREDICTOR_PROMPT,
        peers=("tracker",),
    )


def commander(llm: LLM, tools: ToolRegistry | None = None, **overrides: Any) -> Agent:
    """Leads. Delegates to both teammates and holds the action tools."""
    return _role(
        llm,
        tools,
        overrides,
        name="commander",
        role="Leads the mission: plans, delegates, decides and acts.",
        instructions=COMMANDER_PROMPT,
        peers=("tracker", "predictor"),
        max_steps=20,
    )


def _role(
    llm: LLM, tools: ToolRegistry | None, overrides: dict[str, Any], **defaults: Any
) -> Agent:
    return Agent(llm=llm, tools=tools or ToolRegistry(), **{**defaults, **overrides})


ROLES: dict[str, Callable[..., Agent]] = {
    "tracker": tracker,
    "predictor": predictor,
    "commander": commander,
}


def build_team(
    llm: LLM | Mapping[str, LLM],
    toolbox: ToolRegistry,
    grants: Mapping[str, Iterable[str]],
    **team_options: Any,
) -> Team:
    """Assemble the standard triad with the Commander as lead.

    Args:
        llm: One backend for every role, or a mapping of role name to backend.
        toolbox: The shared registry holding every domain tool.
        grants: Role name to the toolbox tools that role may call. Grant a tool
            to more than one role to share it.
        **team_options: Passed to :class:`Team`, for example ``on_event`` or ``approve``.
    """
    unknown = set(grants) - set(ROLES)
    if unknown:
        raise KeyError(f"Unknown role(s) in grants: {', '.join(sorted(unknown))}")
    if isinstance(llm, Mapping) and (missing := [name for name in ROLES if name not in llm]):
        raise ValueError(f"No model backend given for: {', '.join(missing)}")
    agents = [
        make(llm[name] if isinstance(llm, Mapping) else llm, toolbox.view(grants.get(name, ())))
        for name, make in ROLES.items()
    ]
    return Team(agents, lead="commander", **team_options)
