from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field

from core.budget import TokenUsage


class ContentPart(BaseModel):
    """Single multimodal content element (text or image blob reference)."""

    type: Literal["text", "image_ref", "image_base64"]
    text: str | None = None
    image_ref: str | None = None
    image_base64: str | None = None
    mime_type: str = "image/png"
    meta: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_text(cls, text: str) -> ContentPart:
        return cls(type="text", text=text)

    @classmethod
    def from_image_ref(cls, ref: str, **meta: Any) -> ContentPart:
        return cls(type="image_ref", image_ref=ref, meta=meta)


class ToolCallRequest(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    parts: list[ContentPart] = Field(default_factory=list)
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    tool_call_id: str | None = None
    tool_name: str | None = None
    cache_control: Literal["ephemeral"] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(p.text for p in self.parts if p.type == "text" and p.text is not None)

    @property
    def image_refs(self) -> list[str]:
        return [p.image_ref for p in self.parts if p.type == "image_ref" and p.image_ref]

    @classmethod
    def system(cls, text: str, *, cache: bool = True) -> Message:
        return cls(
            role="system",
            parts=[ContentPart.from_text(text)],
            cache_control="ephemeral" if cache else None,
        )

    @classmethod
    def user(cls, text: str, image_refs: list[str] | None = None) -> Message:
        parts = [ContentPart.from_text(text)]
        for ref in image_refs or []:
            parts.append(ContentPart.from_image_ref(ref))
        return cls(role="user", parts=parts)

    @classmethod
    def assistant(
        cls,
        text: str = "",
        tool_calls: list[ToolCallRequest] | None = None,
    ) -> Message:
        parts = [ContentPart.from_text(text)] if text else []
        return cls(role="assistant", parts=parts, tool_calls=list(tool_calls or []))

    @classmethod
    def tool_result(
        cls,
        tool_call_id: str,
        tool_name: str,
        text: str,
        image_refs: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Message:
        parts = [ContentPart.from_text(text)]
        for ref in image_refs or []:
            parts.append(ContentPart.from_image_ref(ref))
        return cls(
            role="tool",
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            parts=parts,
            metadata=dict(metadata or {}),
        )


class ModelResponse(BaseModel):
    model_name: str
    text: str = ""
    thinking: str = ""
    stop_reason: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: int = 0
    raw: dict[str, Any] = Field(default_factory=dict)


T = TypeVar("T", bound=BaseModel)


class ModelAdapter(ABC):
    """Unified multimodal model adapter supporting text, images, tools, and structured outputs."""

    name: str = "base-model"

    @abstractmethod
    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        span_id: str | None = None,
    ) -> ModelResponse:
        ...

    async def generate_structured(
        self,
        messages: list[Message],
        response_schema: type[T],
        *,
        span_id: str | None = None,
    ) -> tuple[T, ModelResponse]:
        """Generate a response validated against a Pydantic schema."""
        schema_hint = response_schema.model_json_schema()
        augmented = list(messages) + [
            Message.user(
                f"Respond strictly with JSON matching this schema:\n{schema_hint}"
            )
        ]
        response = await self.generate(augmented, tools=None, span_id=span_id)
        parsed = response_schema.model_validate_json(response.text)
        return parsed, response
