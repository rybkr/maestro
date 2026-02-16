"""The Conductor. Decomposes tasks, assigns agents, manages execution."""

from __future__ import annotations

import json
import time
from typing import Any

from maestro.models import (
    Task,
    TaskStatus,
    AgentConfig,
    AgentState,
    AgentStatus,
    Message,
    RiskLevel,
    ApprovalDecision,
    PerformanceState,
)
from maestro.llm.client import LLMClient, LLMResponse
from maestro.score.store import TaskStore
from maestro.approval.gate import ApprovalGate
from maestro.observability.events import EventBus


DECOMPOSITION_PROMPT: str = """You are a task decomposition engine. Given a high-level goal,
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


AGENT_PROMPT_TEMPLATE: str = """You are a specialized {role} agent.
Your task: {task_description}

{context}

Do the work. Be specific and thorough. Output your result directly."""


class Conductor:
    def __init__(
        self,
        llm: LLMClient,
        event_bus: EventBus,
        approval_gate: ApprovalGate,
        planning_model: str | None = None,
    ):
        self.llm = llm
        self.bus = event_bus
        self.gate = approval_gate
        self.store = TaskStore(event_bus)
        self.agents: dict[str, AgentConfig] = {}
        self.agent_states: dict[str, AgentState] = {}
        self.planning_model = planning_model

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

            role = t.get("role", "")
            agent = self._find_agent_for_role(role)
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
                        {
                            "blocked_tasks": [t.id for t in pending],
                        },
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

        dep_context = self._gather_dependency_results(task)
        context = f"Context from prior tasks:\n{dep_context}" if dep_context else ""

        system = AGENT_PROMPT_TEMPLATE.format(
            role=config.role,
            task_description=task.description,
            context=context,
        )

        try:
            resp = self.llm.complete(
                messages=[{"role": "user", "content": task.description}],
                system=system,
                model=config.model,
                max_tokens=config.max_tokens,
                temperature=config.temperature,
            )
            self._log_llm(agent_name, resp)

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
                {
                    "agent_name": agent_name,
                    "task_id": task.id,
                    "error": str(e),
                },
            )
        finally:
            state.status = AgentStatus.IDLE
            state.current_task_id = None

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
