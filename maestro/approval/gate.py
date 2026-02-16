"""Approval gate - risk-based human-in-the-loop before task/tool execution."""

from __future__ import annotations

import sys
import time
from typing import Callable

from maestro.models import ApprovalDecision, ApprovalRequest, RiskLevel, Task
from maestro.observability.events import EventBus

ApprovalHandler = Callable[[ApprovalRequest], ApprovalDecision]


class ApprovalGate:
    def __init__(
        self, event_bus: EventBus, auto_approve_levels: set[RiskLevel] | None = None
    ):
        self._bus = event_bus
        self._pending: dict[str, ApprovalRequest] = {}
        self._decided: dict[str, ApprovalRequest] = {}
        self._auto_approve: set[RiskLevel] = auto_approve_levels or set()
        self._handler: ApprovalHandler = self._cli_handler

    def set_handler(self, handler: ApprovalHandler) -> None:
        self._handler = handler

    def check(
        self,
        task: Task,
        action_description: str,
        context: dict | None = None,
        risk_level: RiskLevel | None = None,
    ) -> ApprovalRequest:
        """Check whether an action needs approval. Uses risk_level override if provided."""
        effective_risk = risk_level if risk_level is not None else task.risk_level

        if effective_risk in self._auto_approve:
            req = ApprovalRequest(
                task_id=task.id,
                agent_name=task.assigned_agent or "",
                action_description=action_description,
                risk_level=effective_risk,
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
                    "risk_level": effective_risk.value,
                },
            )
            return req

        req = ApprovalRequest(
            task_id=task.id,
            agent_name=task.assigned_agent or "",
            action_description=action_description,
            risk_level=effective_risk,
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
                "risk_level": effective_risk.value,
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
