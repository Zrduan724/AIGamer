from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal

from pydantic import BaseModel, Field

from core.budget import Budget, CancellationToken
from core.events import EventTracer


@dataclass
class ToolContext:
    """Runtime execution context injected into every tool call (preserves mutable session_state)."""

    tracer: EventTracer
    cancel: CancellationToken
    parent_span_id: str | None = None
    budget: Budget | None = None
    session_state: dict[str, Any] = field(default_factory=dict)


class ToolResult(BaseModel):
    ok: bool = True
    output: str = ""
    data: dict[str, Any] = Field(default_factory=dict)
    image_refs: list[str] = Field(default_factory=list)
    error_kind: Literal["validation", "transient", "fatal"] | None = None
    error_message: str | None = None
    retries_used: int = 0
    duration_ms: int = 0
    escalate: bool = False


ToolHandler = Callable[[BaseModel, ToolContext], Awaitable[ToolResult]]


class ToolSpec(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler
    risk_level: Literal["safe", "guarded", "high_risk"] = "safe"
    timeout_s: float = 30.0
    tags: list[str] = Field(default_factory=list)

    def to_json_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.args_model.model_json_schema(),
        }
