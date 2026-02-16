"""Tool abstractions for agent tool-use."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from maestro.models import RiskLevel


@dataclass
class ToolParam:
    name: str
    type: str
    description: str
    required: bool = True
    enum: list[str] | None = None


@dataclass
class ToolDef:
    name: str
    description: str
    params: list[ToolParam]
    handler: Callable[..., str]
    risk_level: RiskLevel = RiskLevel.LOW

    def to_llm_schema(self) -> dict[str, Any]:
        """Convert to OpenAI-compatible tool schema dict (what LiteLLM expects)."""
        properties: dict[str, Any] = {}
        required: list[str] = []

        for p in self.params:
            prop: dict[str, Any] = {"type": p.type, "description": p.description}
            if p.enum:
                prop["enum"] = p.enum
            properties[p.name] = prop
            if p.required:
                required.append(p.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


class ToolRegistry:
    """Registers ToolDefs by name, resolves schemas, executes tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDef] = {}

    def register(self, tool: ToolDef) -> None:
        self._tools[tool.name] = tool

    def register_many(self, tools: list[ToolDef]) -> None:
        for tool in tools:
            self.register(tool)

    def get(self, name: str) -> ToolDef | None:
        return self._tools.get(name)

    def get_schemas(self, names: list[str] | None = None) -> list[dict[str, Any]]:
        """Return LLM-ready tool schemas for the given names (or all if None)."""
        if names is None:
            return [t.to_llm_schema() for t in self._tools.values()]
        return [self._tools[n].to_llm_schema() for n in names if n in self._tools]

    def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a tool by name with the given arguments. Returns result string."""
        tool = self._tools.get(name)
        if not tool:
            return f"Error: unknown tool '{name}'"
        try:
            return tool.handler(**arguments)
        except Exception as e:
            return f"Error executing {name}: {e}"

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())
