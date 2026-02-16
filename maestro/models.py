"""Core data models for Maestro.

All models are plain dataclasses that serialize to/from JSON.
"""

from __future__ import annotations

import uuid
import time
import json
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    PENDING = "pending"
    BLOCKED = "blocked"
    READY = "ready"
    ASSIGNED = "assigned"
    RUNNING = "running"
    AWAITING_APPROVAL = "awaiting_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class AgentStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    WAITING = "waiting"
    TERMINATED = "terminated"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ApprovalDecision(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    MODIFIED = "modified"


@dataclass
class Message:
    role: str
    content: str
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_llm_format(self) -> dict:
        return {"role": self.role, "content": self.content}


@dataclass
class Task:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    name: str = ""
    description: str = ""
    status: TaskStatus = TaskStatus.PENDING
    parent_id: str | None = None
    dependencies: list[str] = field(default_factory=list)
    assigned_agent: str | None = None
    risk_level: RiskLevel = RiskLevel.MEDIUM
    result: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    completed_at: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["status"] = self.status.value
        d["risk_level"] = self.risk_level.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Task:
        d = d.copy()
        d["status"] = TaskStatus(d["status"])
        d["risk_level"] = RiskLevel(d["risk_level"])
        return cls(**d)


@dataclass
class AgentConfig:
    name: str
    role: str
    system_prompt: str
    model: str = "anthropic/claude-sonnet-4-20250514"
    tools: list[str] = field(default_factory=list)
    max_tokens: int = 4096
    temperature: float = 0.0


@dataclass
class AgentState:
    config: AgentConfig
    status: AgentStatus = AgentStatus.IDLE
    current_task_id: str | None = None
    messages: list[Message] = field(default_factory=list)
    tokens_used: int = 0
    cost_usd: float = 0.0
    tasks_completed: int = 0
    created_at: float = field(default_factory=time.time)
    last_active_at: float | None = None


@dataclass
class ApprovalRequest:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str = ""
    agent_name: str = ""
    action_description: str = ""
    risk_level: RiskLevel = RiskLevel.HIGH
    context: dict[str, Any] = field(default_factory=dict)
    decision: ApprovalDecision = ApprovalDecision.PENDING
    feedback: str | None = None
    requested_at: float = field(default_factory=time.time)
    decided_at: float | None = None


@dataclass
class Event:
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    event_type: str = ""
    source: str = ""
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


@dataclass
class PerformanceState:
    id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    goal: str = ""
    tasks: dict[str, Task] = field(default_factory=dict)
    agents: dict[str, AgentState] = field(default_factory=dict)
    approvals: dict[str, ApprovalRequest] = field(default_factory=dict)
    events: list[Event] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    total_cost_usd: float = 0.0
    total_tokens: int = 0
