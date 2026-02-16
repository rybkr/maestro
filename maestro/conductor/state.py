"""Core state definitions for Maestro"""

import operator
from typing import Annotated, TypedDict


class MaestroState(TypedDict):
    """Shared state across all agents in the performance."""

    messages: Annotated[list[dict], operator.add]
    current_agent: str | None
    task_desc: str
    requires_approval: bool
    approval_granted: bool
    completed: bool
