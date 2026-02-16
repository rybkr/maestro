"""Conductor — decomposes goals into tasks, assigns agents, manages execution."""

from __future__ import annotations

import json
import time

from maestro.models import (
    AgentConfig,
    AgentState,
    AgentStatus,
    ApprovalDecision,
    PerformanceState,
    RiskLevel,
    Task,
    TaskStatus,
)
from maestro.llm.client import LLMClient, LLMResponse
from maestro.score.store import TaskStore
from maestro.approval.gate import ApprovalGate
from maestro.observability.events import EventBus
from maestro.tools.base import ToolRegistry

DECOMPOSITION_PROMPT = """You are a task decomposition engine. Given a high-level goal,
break it into concrete, independent subtasks that can be assigned to specialized agents.

Available agent roles: {roles}

Respond with JSON only. No markdown fences. Format:
{{
  "tasks": [
    {{
      "name": "short_task_name",
      "description": "What to do, specifically.",
      "role": "which agent role should handle this",
      "dependencies": ["name of task this depends on, if any"],
      "risk_level": "low|medium|high|critical"
    }}
  ]
}}

Keep tasks focused. Each task should be completable by a single agent in one pass.
If a task has no dependencies, use an empty list."""

AGENT_PROMPT_TEMPLATE = """You are a specialized {role} agent.
Your task: {task_description}

{workspace_context}

{context}

{tool_instructions}

Do the work. Be specific and thorough. Output your result directly."""

TOOL_INSTRUCTIONS = """You have access to the following tools:

{tool_list}

Use tools to interact with the filesystem and execute commands as needed.
When you have completed your task, provide a final summary of what you did."""

MAX_TOOL_ITERATIONS = 25


class Conductor:
    def __init__(
        self,
        llm: LLMClient,
        event_bus: EventBus,
        approval_gate: ApprovalGate,
        planning_model: str | None = None,
        tool_registry: ToolRegistry | None = None,
        workspace_context: str = "",
    ):
        self.llm = llm
        self.bus = event_bus
        self.gate = approval_gate
        self.store = TaskStore(event_bus)
        self.agents: dict[str, AgentConfig] = {}
        self.agent_states: dict[str, AgentState] = {}
        self.planning_model = planning_model
        self.tool_registry = tool_registry
        self.workspace_context = workspace_context

    def register_agent(self, config: AgentConfig) -> None:
        self.agents[config.name] = config
        self.agent_states[config.name] = AgentState(config=config)
        self.bus.emit(
            "agent.registered",
            "conductor",
            {
                "agent_name": config.name,
                "role": config.role,
                "model": config.model,
                "tools": config.tools,
            },
        )

    def decompose(self, goal: str) -> list[Task]:
        roles = ", ".join(f"{a.name} ({a.role})" for a in self.agents.values())
        system = DECOMPOSITION_PROMPT.format(roles=roles)

        self.bus.emit("system.decomposing", "conductor", {"goal": goal})

        resp = self.llm.complete(
            messages=[{"role": "user", "content": goal}],
            system=system,
            model=self.planning_model,
        )
        self._log_llm("conductor", resp)

        raw = resp.content.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]

        plan = json.loads(raw)

        name_to_id: dict[str, str] = {}
        tasks: list[Task] = []

        for t in plan["tasks"]:
            task = Task(
                name=t["name"],
                description=t["description"],
                risk_level=RiskLevel(t.get("risk_level", "medium")),
            )
            name_to_id[t["name"]] = task.id

            agent = self._find_agent_for_role(t.get("role", ""))
            if agent:
                task.assigned_agent = agent.name

            tasks.append((task, t.get("dependencies", [])))

        created = []
        for task, dep_names in tasks:
            task.dependencies = [name_to_id[n] for n in dep_names if n in name_to_id]
            self.store.add(task)
            created.append(task)

        self.bus.emit(
            "system.plan_ready",
            "conductor",
            {
                "task_count": len(created),
                "tasks": [
                    {"id": t.id, "name": t.name, "status": t.status.value}
                    for t in created
                ],
            },
        )
        return created

    def run(self, goal: str) -> PerformanceState:
        perf = PerformanceState(goal=goal)
        self.bus.emit("system.started", "conductor", {"goal": goal})

        tasks = self.decompose(goal)
        max_iterations = len(tasks) * 3
        iteration = 0

        while iteration < max_iterations:
            iteration += 1
            ready = self.store.get_ready()
            if not ready:
                pending = [
                    t
                    for t in self.store.get_all()
                    if t.status
                    not in (
                        TaskStatus.COMPLETED,
                        TaskStatus.FAILED,
                        TaskStatus.CANCELLED,
                    )
                ]
                if not pending:
                    break
                if all(t.status == TaskStatus.BLOCKED for t in pending):
                    self.bus.emit(
                        "system.deadlock",
                        "conductor",
                        {"blocked_tasks": [t.id for t in pending]},
                    )
                    break
                continue

            for task in ready:
                self._execute_task(task)

        perf.tasks = {t.id: t for t in self.store.get_all()}
        perf.agents = dict(self.agent_states)
        perf.completed_at = time.time()
        perf.total_tokens = sum(a.tokens_used for a in self.agent_states.values())
        perf.total_cost_usd = sum(a.cost_usd for a in self.agent_states.values())

        self.bus.emit(
            "system.completed",
            "conductor",
            {
                "total_tokens": perf.total_tokens,
                "total_cost_usd": perf.total_cost_usd,
                "tasks_completed": sum(
                    1 for t in perf.tasks.values() if t.status == TaskStatus.COMPLETED
                ),
                "tasks_failed": sum(
                    1 for t in perf.tasks.values() if t.status == TaskStatus.FAILED
                ),
            },
        )
        return perf

    def _execute_task(self, task: Task) -> None:
        agent_name = task.assigned_agent
        if not agent_name or agent_name not in self.agents:
            agent = self._find_agent_for_role("general")
            if not agent:
                agent = list(self.agents.values())[0] if self.agents else None
            if not agent:
                self.store.update_status(
                    task.id, TaskStatus.FAILED, error="No agent available"
                )
                return
            agent_name = agent.name
            task.assigned_agent = agent_name

        config = self.agents[agent_name]
        state = self.agent_states[agent_name]

        approval = self.gate.check(
            task,
            action_description=f"Execute task: {task.name} — {task.description}",
            context={"agent": agent_name, "model": config.model},
        )

        if approval.decision == ApprovalDecision.REJECTED:
            self.store.update_status(task.id, TaskStatus.CANCELLED)
            return

        if approval.decision == ApprovalDecision.MODIFIED and approval.feedback:
            task.description = (
                f"{task.description}\n\nHuman modification: {approval.feedback}"
            )

        self.store.update_status(task.id, TaskStatus.RUNNING)
        state.status = AgentStatus.RUNNING
        state.current_task_id = task.id
        state.last_active_at = time.time()
        task.started_at = time.time()

        self.bus.emit(
            "agent.executing",
            "conductor",
            {
                "agent_name": agent_name,
                "task_id": task.id,
                "task_name": task.name,
            },
        )

        if config.tools and self.tool_registry:
            self._execute_with_tool_loop(task, config, state)
        else:
            self._execute_single_shot(task, config, state)

    def _execute_single_shot(
        self, task: Task, config: AgentConfig, state: AgentState
    ) -> None:
        dep_context = self._gather_dependency_results(task)
        context = f"Context from prior tasks:\n{dep_context}" if dep_context else ""

        system = AGENT_PROMPT_TEMPLATE.format(
            role=config.role,
            task_description=task.description,
            workspace_context=self.workspace_context,
            context=context,
            tool_instructions="",
        )

        try:
            resp = self.llm.complete(
                messages=[{"role": "user", "content": task.description}],
                system=system,
                model=config.model,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
            )
            self._log_llm(config.name, resp)

            task.result = resp.content
            task.completed_at = time.time()
            state.tokens_used += resp.input_tokens + resp.output_tokens
            state.cost_usd += resp.cost_usd
            state.tasks_completed += 1

            self.store.update_status(task.id, TaskStatus.COMPLETED, result=resp.content)

        except Exception as e:
            self.store.update_status(task.id, TaskStatus.FAILED, error=str(e))
            self.bus.emit(
                "error.agent",
                "conductor",
                {"agent_name": config.name, "task_id": task.id, "error": str(e)},
            )
        finally:
            state.status = AgentStatus.IDLE
            state.current_task_id = None

    def _execute_with_tool_loop(
        self, task: Task, config: AgentConfig, state: AgentState
    ) -> None:
        """Multi-turn loop: call LLM, execute tool calls, feed results back."""
        dep_context = self._gather_dependency_results(task)
        context = f"Context from prior tasks:\n{dep_context}" if dep_context else ""

        tool_schemas = self.tool_registry.get_schemas(config.tools or None)
        tool_names = config.tools or self.tool_registry.tool_names

        system = AGENT_PROMPT_TEMPLATE.format(
            role=config.role,
            task_description=task.description,
            workspace_context=self.workspace_context,
            context=context,
            tool_instructions=TOOL_INSTRUCTIONS.format(
                tool_list=self._build_tool_descriptions(tool_names),
            ),
        )

        messages: list[dict] = [{"role": "user", "content": task.description}]

        try:
            for _ in range(MAX_TOOL_ITERATIONS):
                resp = self.llm.complete(
                    messages=messages,
                    system=system,
                    model=config.model,
                    max_tokens=config.max_tokens,
                    temperature=config.temperature,
                    tools=tool_schemas,
                )
                self._log_llm(config.name, resp)
                state.tokens_used += resp.input_tokens + resp.output_tokens
                state.cost_usd += resp.cost_usd

                if not resp.tool_calls:
                    task.result = resp.content
                    task.completed_at = time.time()
                    state.tasks_completed += 1
                    self.store.update_status(
                        task.id, TaskStatus.COMPLETED, result=resp.content
                    )
                    return

                messages.append(self._build_assistant_message(resp))

                for tc in resp.tool_calls:
                    result = self._execute_tool_call(task, tc.id, tc.name, tc.arguments)
                    messages.append(
                        {"role": "tool", "tool_call_id": tc.id, "content": result}
                    )

            task.result = resp.content or "(max tool iterations reached)"
            task.completed_at = time.time()
            state.tasks_completed += 1
            self.store.update_status(task.id, TaskStatus.COMPLETED, result=task.result)

        except Exception as e:
            self.store.update_status(task.id, TaskStatus.FAILED, error=str(e))
            self.bus.emit(
                "error.agent",
                "conductor",
                {"agent_name": config.name, "task_id": task.id, "error": str(e)},
            )
        finally:
            state.status = AgentStatus.IDLE
            state.current_task_id = None

    def _execute_tool_call(
        self, task: Task, call_id: str, tool_name: str, arguments: dict
    ) -> str:
        tool_def = self.tool_registry.get(tool_name)
        if not tool_def:
            return f"Error: unknown tool '{tool_name}'"

        approval = self.gate.check(
            task,
            action_description=f"Tool call: {tool_name}({json.dumps(arguments, default=str)})",
            context={"tool": tool_name, "arguments": arguments},
            risk_level=tool_def.risk_level,
        )

        if approval.decision == ApprovalDecision.REJECTED:
            self.bus.emit(
                "tool.rejected",
                "conductor",
                {
                    "task_id": task.id,
                    "tool_name": tool_name,
                    "reason": approval.feedback or "rejected by user",
                    "detail": self._tool_call_detail(tool_name, arguments),
                },
            )
            return f"Tool call rejected: {approval.feedback or 'rejected by user'}"

        self.bus.emit(
            "tool.called",
            "conductor",
            {
                "task_id": task.id,
                "tool_name": tool_name,
                "arguments": arguments,
                "detail": self._tool_call_detail(tool_name, arguments),
            },
        )

        result = self.tool_registry.execute(tool_name, arguments)

        self.bus.emit(
            "tool.result",
            "conductor",
            {
                "task_id": task.id,
                "tool_name": tool_name,
                "result_length": len(result),
                "detail": self._tool_result_detail(tool_name, result),
            },
        )

        return result

    def _build_assistant_message(self, resp: LLMResponse) -> dict:
        """Format an LLM response with tool_calls for multi-turn conversation."""
        msg: dict = {"role": "assistant"}
        if resp.content:
            msg["content"] = resp.content
        if resp.tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in resp.tool_calls
            ]
        return msg

    def _gather_dependency_results(self, task: Task) -> str:
        parts = []
        for dep_id in task.dependencies:
            dep = self.store.get(dep_id)
            if dep and dep.result:
                parts.append(f"[{dep.name}]: {dep.result}")
        return "\n\n".join(parts)

    def _find_agent_for_role(self, role: str) -> AgentConfig | None:
        for agent in self.agents.values():
            if agent.role == role or agent.name == role:
                return agent
        return None

    def _build_tool_descriptions(self, tool_names: list[str]) -> str:
        """Format tool names with parameter signatures and descriptions."""
        lines: list[str] = []
        for name in tool_names:
            tool_def = self.tool_registry.get(name) if self.tool_registry else None
            if tool_def:
                param_names = ", ".join(p.name for p in tool_def.params)
                lines.append(f"- {name}({param_names}) — {tool_def.description}")
            else:
                lines.append(f"- {name}")
        return "\n".join(lines)

    def _tool_call_detail(self, tool_name: str, arguments: dict) -> str:
        """Short human-readable summary of a tool call."""
        match tool_name:
            case "read_file":
                return f"path={arguments.get('path', '?')}"
            case "write_file":
                content = arguments.get("content", "")
                return f"path={arguments.get('path', '?')} {len(content)} bytes"
            case "list_directory":
                return f"path={arguments.get('path', '.')}"
            case "search_files":
                return f"pattern='{arguments.get('pattern', '')}' path={arguments.get('path', '.')}"
            case "search_content":
                return f"pattern='{arguments.get('pattern', '')}' path={arguments.get('path', '.')}"
            case "execute_command":
                cmd = arguments.get("command", "")
                if len(cmd) > 60:
                    cmd = cmd[:57] + "..."
                return f"cmd='{cmd}'"
            case _:
                pairs = list(arguments.items())[:2]
                return " ".join(f"{k}={v}" for k, v in pairs) if pairs else ""

    def _tool_result_detail(self, tool_name: str, result: str) -> str:
        """Short human-readable summary of a tool result."""
        size = len(result)
        if size >= 1024:
            size_str = f"{size / 1024:.1f}KB"
        else:
            size_str = f"{size} chars"

        match tool_name:
            case "read_file" | "write_file":
                return size_str
            case "list_directory":
                entries = len(result.strip().splitlines()) if result.strip() else 0
                return f"{entries} entries"
            case "search_files":
                matches = len(result.strip().splitlines()) if result.strip() else 0
                return f"{matches} files" if matches else "0 matches"
            case "search_content":
                matches = len(result.strip().splitlines()) if result.strip() else 0
                return f"{matches} matches" if matches else "0 matches"
            case "execute_command":
                parts = []
                if result.endswith(result.rstrip()):
                    # check for trailing exit code line
                    lines = result.rstrip().rsplit("\n", 1)
                    if len(lines) > 1 and lines[-1].startswith("exit="):
                        parts.append(lines[-1])
                parts.append(size_str)
                return " ".join(parts)
            case _:
                return size_str

    def _log_llm(self, source: str, resp: LLMResponse) -> None:
        self.bus.emit(
            "llm.response",
            source,
            {
                "model": resp.model,
                "tokens": resp.input_tokens + resp.output_tokens,
                "input_tokens": resp.input_tokens,
                "output_tokens": resp.output_tokens,
                "cost_usd": resp.cost_usd,
                "latency_ms": resp.latency_ms,
            },
        )
