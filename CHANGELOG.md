# Changelog

## 0.2.0 (2026-11-26)

### Added

- **Restock Planner example.** A second mission with three-level delegation, a retried
  tool failure, an approval policy that blocks an oversized order, and a written deliverable.
- **`agent_triad.testing.MockMessagesAPI`.** A local stand-in for the Messages API that
  serves scripted models to the real `anthropic` client and rejects requests that break
  the API's transcript rules.
- **`--mock-api` mode** for both examples.
- Logo and README graphics under `assets/`.

### Fixed

- Tool arguments are checked against the tool's schema before the tool runs. A wrongly
  typed, missing or unexpected argument used to reach the function and fail with an
  internal error, or not fail at all.
- An `async` tool function is rejected at registration. It used to be accepted and
  return an un-awaited coroutine as its result.
- A reply with `stop_reason="tool_use"` and no tool call raises `AgentError`. It used to
  send an empty message on the next turn.
- An approval policy that raises now blocks the action. It used to crash the mission.
- An `on_event` callback that raises no longer stops the mission.
- Token usage is counted per model call, so a teammate that fails part-way is still counted.
- `ScriptedLLM` is stateless and safe to share between agents and nested conversations.
- `build_team` reports a missing model backend, and `Team` reports a tool whose name
  clashes with a built-in tool, with clear errors.
- A `null` for an optional argument is treated as "use the default".

## 0.1.0 (2026-11-26)

- First release: toolbox, blackboard, agent loop, team runtime, the three roles, an
  Anthropic backend, a scripted backend, and the Capacity Watch example.
