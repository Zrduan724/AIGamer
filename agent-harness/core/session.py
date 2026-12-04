from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from core.events import new_id, now_ms
from models.base import Message, ModelResponse
from tools.schema import ToolResult


class SessionEvent(BaseModel):
    """Canonical record in session history; projected by ContextEngine for each model turn."""

    index: int
    ts: int = Field(default_factory=now_ms)
    kind: Literal["user", "assistant", "tool_result", "compaction_summary", "system_note"]
    message: Message
    metadata: dict[str, Any] = Field(default_factory=dict)


class Session(BaseModel):
    """Separates complete event trajectory, runtime task state, and resumable checkpoints."""

    session_id: str = Field(default_factory=lambda: new_id("sess"))
    domain: str = "generic"
    task: str = ""
    status: Literal["running", "completed", "cancelled", "budget_exceeded", "failed"] = "running"
    finished: bool = False
    step: int = 0
    events: list[SessionEvent] = Field(default_factory=list)
    compacted_summaries: list[str] = Field(default_factory=list)
    state: dict[str, Any] = Field(default_factory=dict)
    final_output: str = ""
    error: str | None = None
    created_ms: int = Field(default_factory=now_ms)
    updated_ms: int = Field(default_factory=now_ms)

    def _append(
        self,
        kind: Literal["user", "assistant", "tool_result", "compaction_summary", "system_note"],
        message: Message,
        metadata: dict[str, Any] | None = None,
    ) -> SessionEvent:
        evt = SessionEvent(
            index=len(self.events),
            kind=kind,
            message=message,
            metadata=dict(metadata or {}),
        )
        self.events.append(evt)
        self.updated_ms = now_ms()
        return evt

    def add_user_message(self, text: str, image_refs: list[str] | None = None) -> SessionEvent:
        if not self.task:
            self.task = text
        return self._append("user", Message.user(text, image_refs=image_refs))

    def append_model_response(self, response: ModelResponse) -> SessionEvent:
        meta: dict[str, Any] = {
            "model_name": response.model_name,
            "latency_ms": response.latency_ms,
            "usage": response.usage.__dict__,
        }
        if response.thinking:
            meta["thinking"] = response.thinking
        if response.stop_reason:
            meta["stop_reason"] = response.stop_reason
        return self._append(
            "assistant",
            Message.assistant(text=response.text, tool_calls=response.tool_calls),
            metadata=meta,
        )

    def append_tool_result(
        self,
        tool_call_id: str,
        tool_name: str,
        result: ToolResult,
    ) -> SessionEvent:
        text = result.output
        if not result.ok and result.error_kind:
            text = f"[{result.error_kind.upper()} ERROR] {result.error_message or result.output}"
        msg = Message.tool_result(
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            text=text,
            image_refs=list(result.image_refs),
            metadata={
                "ok": result.ok,
                "error_kind": result.error_kind,
                "duration_ms": result.duration_ms,
                "subloop": result.data.get("subloop", False),
            },
        )
        return self._append(
            "tool_result",
            msg,
            metadata={
                "tool_name": tool_name,
                "ok": result.ok,
                "error_kind": result.error_kind,
                "data_keys": sorted(result.data.keys()),
            },
        )

    def add_compaction_summary(self, summary_text: str) -> None:
        self.compacted_summaries.append(summary_text)
        self.updated_ms = now_ms()

    def mark_finished(
        self,
        *,
        status: Literal["completed", "cancelled", "budget_exceeded", "failed"] = "completed",
        final_output: str = "",
        error: str | None = None,
    ) -> None:
        self.status = status
        self.finished = True
        if final_output:
            self.final_output = final_output
        self.error = error
        self.updated_ms = now_ms()
