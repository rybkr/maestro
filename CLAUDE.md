# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Development Commands

```bash
uv sync                  # Install dependencies
uv run python -m maestro.cli "goal"   # Run the orchestrator
uv run ruff check maestro/            # Lint
uv run ruff format maestro/           # Format
```

No test suite exists yet. Python 3.13+ is required.

## Architecture

Maestro is a multi-agent LLM orchestrator that decomposes high-level goals into dependency-aware tasks, assigns them to specialized agents, manages approval workflows, and tracks cost/token metrics.

### Core Flow

1. **CLI** (`maestro/cli.py`) — Parses args, wires up components, registers three default agents (researcher, coder, reviewer)
2. **Conductor** (`maestro/conductor/graph.py`) — Central orchestrator. `decompose(goal)` calls the LLM to break a goal into tasks with dependencies (JSON response parsing). `run(goal)` loops: decompose → get ready tasks → execute each → unblock dependents
3. **TaskStore** (`maestro/score/store.py`) — Manages task lifecycle and dependency resolution. Status flow: `PENDING → BLOCKED → READY → ASSIGNED → RUNNING → COMPLETED/FAILED`
4. **ApprovalGate** (`maestro/approval/gate.py`) — Risk-based human-in-the-loop before execution. Tasks have risk levels (LOW/MEDIUM/HIGH/CRITICAL); low-risk auto-approves by default
5. **LLMClient** (`maestro/llm/client.py`) — Thin wrapper around LiteLLM for universal model support. Tracks tokens, cost, and latency per call
6. **EventBus** (`maestro/observability/events.py`) — Append-only JSONL event log with handler registration. ConsoleObserver for terminal output, MetricsCollector for aggregated stats

### Key Patterns

- **Event-driven**: All state changes emit events (prefixed `task.*`, `agent.*`, `approval.*`, `llm.*`, `system.*`, `error.*`) through EventBus
- **Dependency graph**: Tasks declare dependencies; TaskStore auto-determines BLOCKED/READY status and unblocks dependents on completion
- **Pluggable approval**: ApprovalGate accepts custom handler functions; CLI handler is the default
- **Agent registry**: Conductor maintains agents as `AgentConfig` (definition) + `AgentState` (runtime tracking)
- **All models are dataclasses** (`maestro/models.py`) with `to_dict()`/`from_dict()` serialization
