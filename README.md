<h1 align="center">
  <img src="assets/banner.svg" alt="agent-triad: three agents, one mission, no human in the loop" width="100%">
</h1>

<p align="center">
  <a href="https://github.com/busalim96/agent-triad/actions/workflows/ci.yml"><img src="https://github.com/busalim96/agent-triad/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-blue" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/core%20dependencies-0-brightgreen" alt="No core dependencies">
  <img src="https://img.shields.io/badge/mypy-strict-blue" alt="mypy strict">
</p>

**Three agents, one mission, no human in the loop.** A Tracker observes, a Predictor forecasts, and a Commander decides and acts. They share one toolbox and one blackboard, message each other when they need something, and stop when the mission is done.

The core is about 1,400 lines of typed, standard-library Python that you can read in one sitting. The only optional dependency is the `anthropic` SDK for live runs.

<p align="center">
  <img src="assets/architecture.svg" alt="A mission goes to the Commander, who asks the Tracker for observations and the Predictor for forecasts. The Predictor can also ask the Tracker. All three share one board. The Commander acts and writes the final report." width="100%">
</p>

## Quickstart

```bash
git clone https://github.com/busalim96/agent-triad.git
cd agent-triad
pip install -e .
python examples/restock_planner.py
```

Every example runs three ways:

| Mode | Command | What decides each step | Needs |
| --- | --- | --- | --- |
| Offline | `python examples/restock_planner.py` | Scripted stand-ins for the models | Nothing |
| Mock API | `python examples/restock_planner.py --mock-api` | The same scripts, served over HTTP to the real `anthropic` client | `pip install -e ".[live]"` |
| Live | `python examples/restock_planner.py --live` | Real models | `pip install -e ".[live]"` and `ANTHROPIC_API_KEY` |

## Example missions

<p align="center">
  <img src="assets/demo.svg" alt="Terminal output of the Restock Planner mission. The Commander asks the Predictor, who asks the Tracker. A sales feed timeout is retried, an order above the spending cap is blocked, a smaller order is placed, and the plan is written." width="100%">
</p>

| | `capacity_watch.py` | `restock_planner.py` |
| --- | --- | --- |
| Mission | Find the database hosts about to run out of disk and act on them | Find the products about to sell out, order stock, and write the plan |
| Delegation | Commander asks Tracker, then Predictor | Commander asks Predictor, who asks Tracker (three levels) |
| Failure handling | None needed | A sales feed times out once and the Tracker retries |
| Approval policy | Allows everything | Blocks any order above $2,000, and the Commander orders what fits |
| Output | A final report | A final report and a document, `out/restock_plan.md` |

Both worlds are simulated. This is the plan the Restock Planner team writes:

| SKU | On hand | Sells per day | Days of cover | Lead time | Ordered | Cost | Status |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| cap-olive | 15 | 12.52 | 1.2 | 14 days | 220 | $1,980.00 | capped at $2,000; 120 units need sign-off |
| mug-blue | 40 | 10.46 | 3.8 | 7 days | 192 | $864.00 | ordered in full |
| tee-black | 300 | 5.9 | 50.9 | 10 days | - | - | enough cover |
| tote-canvas | 25 | 5.66 | 4.4 | 10 days | 120 | $1,440.00 | ordered in full |

## Point it at your problem

The role prompts are domain-neutral. You make the team yours by writing tools and granting them to roles.

```python
from agent_triad import AnthropicLLM, ConsoleTracer, ToolContext, ToolRegistry, build_team

toolbox = ToolRegistry()


@toolbox.register
def fetch_orders(region: str, *, ctx: ToolContext) -> dict:
    """Pull today's orders for a region and record them on the shared board.

    Args:
        region: Region code, for example "eu-west".
    """
    orders = warehouse.query(region)  # your system here
    key = f"obs/{region}/orders"
    ctx.board.write(key, orders, author=ctx.agent)
    return {"board_key": key, "count": len(orders)}


@toolbox.register
def forecast_demand(board_key: str, days: int = 7, *, ctx: ToolContext) -> dict:
    """Forecast demand from an order series on the board."""
    ...


@toolbox.register(side_effect=True)  # changes the world, so it goes through `approve`
def place_restock_order(sku: str, quantity: int, reason: str) -> str:
    """Order more stock for a SKU."""
    ...


team = build_team(
    llm=AnthropicLLM(),
    toolbox=toolbox,
    grants={
        "tracker": ["fetch_orders"],
        "predictor": ["forecast_demand"],
        "commander": ["place_restock_order"],
    },
    on_event=ConsoleTracer(),
)
result = team.run("Keep every SKU in eu-west in stock through next week.")
print(result.report)
```

A tool's signature, type hints and docstring become the schema the model sees, so the docstring is worth writing well. A `ctx` parameter is injected at call time and hidden from the model. Grant the same tool to two roles to share it.

`result` carries the final `report`, a `status`, the whole `board`, token `usage`, and every `event` in order.

### Mix models by role

```python
llm = {
    "tracker": AnthropicLLM("claude-haiku-5-5"),  # many cheap sensing calls
    "predictor": AnthropicLLM("claude-sonnet-5-5"),
    "commander": AnthropicLLM("claude-opus-5-5"),  # the decisions
}
team = build_team(llm, toolbox, grants)
```

With one shared `AnthropicLLM()`, the model comes from `TRIAD_MODEL` and defaults to `claude-opus-5-5`.

## How it works

| Piece | File | What it does |
| --- | --- | --- |
| Toolbox | `tools.py` | Turns functions into tools, checks a model's arguments against the schema, injects `ctx`, and returns every failure to the model as an error result. |
| Board | `board.py` | Shared key-value memory with an audit trail. Every agent gets `board_keys`, `board_read` and `board_write`. |
| Agent | `agent.py` | The loop: call the model, run its tool calls, feed results back, stop on a final answer. |
| Team | `team.py` | Wires agents to the board and each other. Builds each agent an `ask_agent` tool limited to its peers. |
| Roles | `roles.py` | The three prompts and `build_team`. |
| Backends | `llm.py` | `AnthropicLLM` for live runs, `ScriptedLLM` for offline runs and tests. |
| Mock API | `testing.py` | `MockMessagesAPI`, a local stand-in for the Messages API that enforces its transcript rules. |
| Tracer | `trace.py` | The console timeline above, driven by run events. |

Agents never see each other's conversations. A request to a teammate starts that teammate fresh, with only the request and the board, so data moves between agents by board key and each context stays small.

## Running without a human

"Completely on their own" needs limits, and each of these is on by default:

- **Step budget.** Every agent has `max_steps`. An agent that runs out returns what it has with status `step_limit`.
- **Depth cap.** `max_depth` stops agents from delegating to each other forever.
- **Checked arguments.** A tool call with a missing, unexpected or wrongly typed argument never reaches your function. The model gets a message saying what to fix.
- **Recoverable failures.** A tool that raises, or a teammate whose model call fails, comes back to the caller as an error result it can work around.
- **No silent truncation.** A reply that was cut off, refused, or empty raises `AgentError` and is never passed along as an answer.
- **Approval hook.** Tools marked `side_effect=True` go through `approve(agent, tool, args)` before they run. The default approves everything; pass your own policy to change that. A policy that raises counts as a refusal.

  ```python
  def approve(agent: str, tool: str, args: dict) -> bool:
      return tool != "place_restock_order" or args["quantity"] <= 500


  team = build_team(llm, toolbox, grants, approve=approve)
  ```

- **Bounded tool output.** Results over 8,000 characters are truncated before they reach a model.
- **Logging cannot stop a mission.** If your `on_event` callback raises, the team warns and carries on.

Tool output and teammate replies reach a model only as tool results. Treat anything a tool reads from the outside world as untrusted input, and keep the approval policy tight on tools that act.

## Test your mission without an API key

`ScriptedLLM` plays a model from a generator: yield tool calls, receive their results, end with an answer. `MockMessagesAPI` serves those same scripts over HTTP, so your mission runs through `AnthropicLLM` and the real `anthropic` client with no key and no network.

```python
from agent_triad import build_team
from agent_triad.testing import MockMessagesAPI


def tracker_script(task):
    (orders,) = yield [("fetch_orders", {"region": "eu-west"})]
    yield f"Recorded {orders['count']} orders at {orders['board_key']}."


def commander_script(task):
    (reply,) = yield [("ask_agent", {"agent": "tracker", "request": "Record today's orders."})]
    yield f"Tracker says: {reply}"


def predictor_script(task):
    yield "Nothing to forecast."


scripts = {"tracker": tracker_script, "predictor": predictor_script, "commander": commander_script}

with MockMessagesAPI(scripts) as api:
    team = build_team(api.llms(), toolbox, grants)
    result = team.run("Check today's orders.")

assert api.rejected == []  # every request obeyed the API's transcript rules
```

The mock answers 400, as the real API does, when a request breaks a transcript rule: roles that do not alternate, a tool call with no matching result, text placed before tool results, a tool that was not declared, or a thinking block that was edited on the way back. It can also answer 529 a set number of times to exercise retries.

It imitates the API's shape, not a model's judgment. A mission that passes here has a correct wire format. Whether a real model makes good decisions with your tools is a separate question, and only a `--live` run answers it.

## Extending

**More agents.** `build_team` is a convenience for the standard triad. For any other line-up, build `Agent` objects and pass them to `Team`:

```python
from agent_triad import Agent, Team, commander, predictor, tracker

auditor = Agent(
    name="auditor", role="Checks decisions against policy.", instructions="...", llm=llm
)
lead = commander(llm, peers=("tracker", "predictor", "auditor"))
team = Team([tracker(llm), predictor(llm), lead, auditor], lead="commander")
```

**Another model provider.** Implement one method, `complete(system, messages, tools) -> LLMResponse`, translating to and from the Messages shape used in the transcript. `AnthropicLLM` is the reference implementation.

**Logs.** `on_event` receives every `Event`; write them as JSON lines for replay and evaluation.

## Development

```bash
pip install -e ".[dev]"
pytest && ruff check . && mypy
```

The tests run offline. They cover schema generation, argument checking, tool failures, board sharing, nested delegation, the depth and step limits, the approval hook, and both example missions end to end. The missions also run through the real `anthropic` client against the mock API, and must produce the same result as the offline run.

## Layout

```text
src/agent_triad/   the framework
examples/          two runnable missions
tests/             offline test suite
assets/            logo and README graphics
```
