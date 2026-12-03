from __future__ import annotations

import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol

from pydantic import BaseModel, Field


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def now_ms() -> int:
    return int(time.time() * 1000)


class TraceEvent(BaseModel):
    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    ts: int = Field(default_factory=now_ms)
    type: str
    payload: dict[str, Any] = Field(default_factory=dict)

    def to_flat_dict(self) -> dict[str, Any]:
        """Serialize to the flat JSONL layout documented in Section 06."""
        base = {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "ts": self.ts,
            "type": self.type,
        }
        for key, value in self.payload.items():
            if key not in base:
                base[key] = value
            else:
                base[f"payload_{key}"] = value
        return base


class EventSink(Protocol):
    def write(self, event: TraceEvent) -> None: ...


@dataclass
class SpanContext:
    trace_id: str
    id: str
    parent_id: str | None
    name: str
    started_ms: int = field(default_factory=now_ms)
    attributes: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> int:
        return max(0, now_ms() - self.started_ms)


class EventTracer:
    """Structured event logger supporting nested spans and multiple sinks."""

    def __init__(
        self,
        trace_id: str | None = None,
        sinks: list[EventSink] | None = None,
    ) -> None:
        self.trace_id = trace_id or new_id("tr")
        self._sinks: list[EventSink] = list(sinks or [])
        self._events: list[TraceEvent] = []

    @property
    def events(self) -> list[TraceEvent]:
        return list(self._events)

    def add_sink(self, sink: EventSink) -> None:
        self._sinks.append(sink)

    def emit(
        self,
        event_type: str,
        *,
        span_id: str | None = None,
        parent_span_id: str | None = None,
        **payload: Any,
    ) -> TraceEvent:
        event = TraceEvent(
            trace_id=self.trace_id,
            span_id=span_id or new_id("sp"),
            parent_span_id=parent_span_id,
            type=event_type,
            payload=payload,
        )
        self._events.append(event)
        for sink in self._sinks:
            sink.write(event)
        return event

    @contextmanager
    def span(
        self,
        name: str,
        *,
        parent_span_id: str | None = None,
        start_event: str | None = None,
        end_event: str | None = None,
        **attributes: Any,
    ) -> Iterator[SpanContext]:
        span_ctx = SpanContext(
            trace_id=self.trace_id,
            id=new_id("sp"),
            parent_id=parent_span_id,
            name=name,
            attributes=dict(attributes),
        )
        self.emit(
            start_event or f"{name}.started",
            span_id=span_ctx.id,
            parent_span_id=parent_span_id,
            **attributes,
        )
        status = "ok"
        error_msg: str | None = None
        try:
            yield span_ctx
        except BaseException as exc:
            status = "error"
            error_msg = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            end_payload: dict[str, Any] = {
                "status": status,
                "duration_ms": span_ctx.duration_ms,
                **span_ctx.attributes,
            }
            if error_msg is not None:
                end_payload["error"] = error_msg
            self.emit(
                end_event or f"{name}.completed",
                span_id=span_ctx.id,
                parent_span_id=parent_span_id,
                **end_payload,
            )
