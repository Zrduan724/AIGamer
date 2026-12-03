from __future__ import annotations

from typing import Any

from tools.schema import ToolSpec


class ToolRegistry:
    """Registry for atomic tools and delegated SubLoop tools."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Tool already registered: {spec.name}")
        self._tools[spec.name] = spec

    def replace(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools.keys())

    def schemas(self) -> list[dict[str, Any]]:
        """Deterministic alphabetical ordering preserves Prompt Cache prefix stability."""
        return [self._tools[name].to_json_schema() for name in self.names()]
