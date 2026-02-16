"""Event bus with JSONL persistence, console output, and metrics collection."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Callable

from maestro.models import Event

EventHandler = Callable[[Event], None]


class EventBus:
    def __init__(self, log_path: Path | None = None):
        self._handlers: dict[str, list[EventHandler]] = {}
        self._global_handlers: list[EventHandler] = []
        self._log_file = None

        if log_path:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = open(log_path, "a")

    def on(self, event_type: str, handler: EventHandler) -> None:
        self._handlers.setdefault(event_type, []).append(handler)

    def on_all(self, handler: EventHandler) -> None:
        self._global_handlers.append(handler)

    def emit(
        self, event_type: str, source: str, data: dict[str, Any] | None = None
    ) -> Event:
        event = Event(
            timestamp=time.time(),
            event_type=event_type,
            source=source,
            data=data or {},
        )

        if self._log_file:
            self._log_file.write(event.to_json() + "\n")
            self._log_file.flush()

        for handler in self._global_handlers:
            handler(event)

        for handler in self._handlers.get(event_type, []):
            handler(event)

        return event

    def close(self) -> None:
        if self._log_file:
            self._log_file.close()


class ConsoleObserver:
    COLORS = {
        "task": "\033[36m",
        "agent": "\033[33m",
        "approval": "\033[35m",
        "llm": "\033[32m",
        "tool": "\033[34m",
        "error": "\033[31m",
        "system": "\033[90m",
    }
    RESET = "\033[0m"

    def __call__(self, event: Event) -> None:
        prefix = event.event_type.split(".")[0]
        color = self.COLORS.get(prefix, self.COLORS["system"])
        ts = time.strftime("%H:%M:%S", time.localtime(event.timestamp))

        detail = ""
        d = event.data
        if "tool_name" in d:
            tool = d["tool_name"]
            if d.get("detail"):
                detail = f" {tool}  {d['detail']}"
            else:
                detail = f" [{tool}]"
        elif "task_name" in d:
            detail = f" [{d['task_name']}]"
        if "agent_name" in d:
            detail += f" agent={d['agent_name']}"
        if "status" in d:
            detail += f" status={d['status']}"
        if "tokens" in d:
            detail += f" tokens={d['tokens']}"
        if "cost_usd" in d:
            detail += f" ${d['cost_usd']:.4f}"
        if "error" in d:
            detail += f" error={d['error']}"
        if "reason" in d:
            detail += f" reason={d['reason']}"

        print(f"{color}[{ts}] {event.event_type}{detail}{self.RESET}", file=sys.stderr)


class MetricsCollector:
    def __init__(self):
        self.total_tokens = 0
        self.total_cost = 0.0
        self.tasks_completed = 0
        self.tasks_failed = 0
        self.approvals_requested = 0
        self.approvals_granted = 0
        self.approvals_rejected = 0
        self.llm_calls = 0
        self.tool_calls = 0
        self.tool_rejections = 0
        self._start_time = time.time()

    def __call__(self, event: Event) -> None:
        d = event.data
        match event.event_type:
            case "llm.response":
                self.llm_calls += 1
                self.total_tokens += d.get("tokens", 0)
                self.total_cost += d.get("cost_usd", 0.0)
            case "task.completed":
                self.tasks_completed += 1
            case "task.failed":
                self.tasks_failed += 1
            case "tool.called":
                self.tool_calls += 1
            case "tool.rejected":
                self.tool_rejections += 1
            case "approval.requested":
                self.approvals_requested += 1
            case "approval.decided":
                if d.get("decision") == "approved":
                    self.approvals_granted += 1
                elif d.get("decision") == "rejected":
                    self.approvals_rejected += 1

    def summary(self) -> dict[str, Any]:
        elapsed = time.time() - self._start_time
        return {
            "elapsed_seconds": round(elapsed, 1),
            "llm_calls": self.llm_calls,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost, 4),
            "tasks_completed": self.tasks_completed,
            "tasks_failed": self.tasks_failed,
            "approvals_requested": self.approvals_requested,
            "approvals_granted": self.approvals_granted,
            "approvals_rejected": self.approvals_rejected,
            "tool_calls": self.tool_calls,
            "tool_rejections": self.tool_rejections,
        }

    def print_summary(self) -> None:
        s = self.summary()
        print("\n--- Performance Summary ---", file=sys.stderr)
        for k, v in s.items():
            label = k.replace("_", " ").title()
            print(f"  {label}: {v}", file=sys.stderr)
        print("---", file=sys.stderr)
