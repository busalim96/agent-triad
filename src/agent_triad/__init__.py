"""agent-triad: a Tracker, a Predictor and a Commander that share tools and run a mission."""

from .agent import Agent, AgentError, AgentResult
from .board import Blackboard
from .llm import LLM, AnthropicLLM, LLMResponse, ScriptedLLM, ToolCall, Usage
from .roles import build_team, commander, predictor, tracker
from .team import MissionResult, Team
from .tools import Tool, ToolContext, ToolRegistry, ToolResult
from .trace import ConsoleTracer, Event

__version__ = "0.2.0"

__all__ = [
    "LLM",
    "Agent",
    "AgentError",
    "AgentResult",
    "AnthropicLLM",
    "Blackboard",
    "ConsoleTracer",
    "Event",
    "LLMResponse",
    "MissionResult",
    "ScriptedLLM",
    "Team",
    "Tool",
    "ToolCall",
    "ToolContext",
    "ToolRegistry",
    "ToolResult",
    "Usage",
    "build_team",
    "commander",
    "predictor",
    "tracker",
]
