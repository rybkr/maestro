"""Task store. Manages task lifecycle, dependencies, and persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from maestro.models import Task, TaskStatus, Event
from maestro.observability.events import EventBus


class TaskStore:
    def __init__(self, event_bus: EventBus):
        self._tasks: dict[str, Task] = {}
        self._bus: EventBus = event_bus

    def add(self, task: Task) -> Task:
        self._tasks[task.id] = task

        unmet: list = [d for d in task.dependencies if not self._is_completed(d)]
        task.status = TaskStatus.BLOCKED if unmet else TaskStatus.READY

        self._bus.emit(
            "task.created",
            "store",
            {
                "task_id": task.id,
                "task_name": task.name,
                "status": task.status.value,
                "dependencies": task.dependencies,
            },
        )
        return task

    def get(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def get_ready(self) -> list[Task]:
        return [t for t in self._tasks.values() if t.status == TaskStatus.READY]

    def get_all(self) -> list[Task]:
        return list(self._tasks.values())

    def update_status(self, task_id: str, status: TaskStatus, **kwargs: Any) -> None:
        task: Task = self._tasks[task_id]
        old: TaskStatus = task.status
        task.status = status

        for k, v in kwargs.items():
            if hasattr(task, k):
                setattr(task, k, v)

        self._bus.emit(
            "task.status_changed",
            "store",
            {
                "task_id": task_id,
                "task_name": task.name,
                "old_status": old.value,
                "status": status.value,
            },
        )

        if status == TaskStatus.COMPLETED:
            self._unblock_dependents(task_id)

    def _is_completed(self, task_id: str) -> bool:
        t = self._tasks.get(task_id)
        return t is not None and t.status == TaskStatus.COMPLETED

    def _unblock_dependents(self, completed_id: str) -> None:
        for task in self._tasks.values():
            if (
                task.status != TaskStatus.BLOCKED
                or completed_id not in task.dependencies
            ):
                continue

            unmet = [d for d in task.dependencies if not self._is_completed(d)]
            if not unmet:
                task.status = TaskStatus.READY
                self._bus.emit(
                    "task.unblocked",
                    "store",
                    {
                        "task_id": task.id,
                        "task_name": task.name,
                    },
                )

    def save(self, path: Path) -> None:
        data = {tid: t.to_dict() for tid, t in self._tasks.items()}
        path.write_text(json.dumps(data, indent=2))

    def load(self, path: Path) -> None:
        data = json.loads(path.read_text())
        self._tasks = {tid: Task.from_dict(d) for tid, d in data.items()}
