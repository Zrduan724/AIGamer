from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.context import ContextTransform
from tools.permissions import PermissionRuleFn
from tools.registry import ToolRegistry
from tools.schema import ToolSpec


@dataclass
class DomainExtension:
    """Explicit code-based Domain Registration Interface (Section 03)."""

    name: str
    instructions: str
    static_rules: str = ""
    tools: list[ToolSpec] = field(default_factory=list)
    context_transforms: list[ContextTransform] = field(default_factory=list)
    permission_rules: list[PermissionRuleFn] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def register_into(self, registry: ToolRegistry) -> None:
        for spec in self.tools:
            registry.register(spec)
