"""Approval gate. Blocks execution until a human decides."""

from __future__ import annotations

import sys
import time
from typing import Callable, Any

from maestro.models import (
    ApprovalRequest,
    ApprovalDecision,
    RiskLevel,
    Task,
)
from maestro.observability.events import EventBus

ApprovalHandler = Callable[[ApprovalRequest], ApprovalDecision]


class ApprovalGate:
    def __init__(
        self, event_bus: EventBus, auto_approve_levels: set[RiskLevel] | None = None
    ):
        self._bus: EventBus = event_bus
        self._pending: dict[str, ApprovalRequest] = {}
        self._decided: dict[str, ApprovalRequest] = {}
        self._auto_approve: set[RiskLevel] = auto_approve_levels or set()
        self._handler: ApprovalHandler = self._cli_handler

    def set_handler(self, handler: ApprovalHandler) -> None:
        self._handler = handler

    def check(
        self, task: Task, action_description: str, context: dict | None = None
    ) -> ApprovalRequest:
        if task.risk_level in self._auto_approve:
            req = ApprovalRequest(
                task_id=task.id,
                agent_name=task.assigned_agent or "",
                action_description=action_description,
                risk_level=task.risk_level,
                context=context or {},
                decision=ApprovalDecision.APPROVED,
                decided_at=time.time(),
            )
            self._decided[req.id] = req
            self._bus.emit(
                "approval.auto_approved",
                "gate",
                {
                    "approval_id": req.id,
                    "task_id": task.id,
                    "risk_level": task.risk_level.value,
                },
            )
            return req

        req = ApprovalRequest(
            task_id=task.id,
            agent_name=task.assigned_agent or "",
            action_description=action_description,
            risk_level=task.risk_level,
            context=context or {},
        )
        self._pending[req.id] = req

        self._bus.emit(
            "approval.requested",
            "gate",
            {
                "approval_id": req.id,
                "task_id": task.id,
                "task_name": task.name,
                "agent_name": req.agent_name,
                "risk_level": task.risk_level.value,
                "action": action_description,
            },
        )

        decision = self._handler(req)
        req.decision = decision
        req.decided_at = time.time()

        del self._pending[req.id]
        self._decided[req.id] = req

        self._bus.emit(
            "approval.decided",
            "gate",
            {
                "approval_id": req.id,
                "task_id": task.id,
                "decision": decision.value,
                "feedback": req.feedback,
            },
        )
        return req

    def _cli_handler(self, req: ApprovalRequest) -> ApprovalDecision:
        print(f"\n{'=' * 60}", file=sys.stderr)
        print(f"APPROVAL REQUIRED [{req.risk_level.value.upper()}]", file=sys.stderr)
        print(f"  Task:   {req.task_id}", file=sys.stderr)
        print(f"  Agent:  {req.agent_name}", file=sys.stderr)
        print(f"  Action: {req.action_description}", file=sys.stderr)
        if req.context:
            for k, v in req.context.items():
                print(f"  {k}: {v}", file=sys.stderr)
        print(f"{'=' * 60}", file=sys.stderr)

        while True:
            choice = input("[a]pprove / [r]eject / [m]odify > ").strip().lower()
            if choice in ("a", "approve"):
                return ApprovalDecision.APPROVED
            elif choice in ("r", "reject"):
                req.feedback = input("Reason: ").strip()
                return ApprovalDecision.REJECTED
            elif choice in ("m", "modify"):
                req.feedback = input("Modifications: ").strip()
                return ApprovalDecision.MODIFIED
