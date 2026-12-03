from __future__ import annotations

import asyncio
import time
from typing import Any

from pydantic import ValidationError

from core.budget import Budget, CancellationToken, CancelledError
from core.events import EventTracer
from models.base import ToolCallRequest
from tools.errors import (
    ToolErrorKind,
    ToolExecutionError,
)
from tools.permissions import PermissionPolicy
from tools.registry import ToolRegistry
from tools.schema import ToolContext, ToolResult


class ToolRuntime:
    """Unified tool execution pipeline: validation -> guardrails -> timeout/cancel -> retry."""

    def __init__(
        self,
        registry: ToolRegistry,
        tracer: EventTracer,
        *,
        permissions: PermissionPolicy | None = None,
        transient_max_retries: int = 2,
        transient_backoff_s: float = 0.2,
    ) -> None:
        self.registry = registry
        self.tracer = tracer
        self.permissions = permissions or PermissionPolicy()
        self.transient_max_retries = transient_max_retries
        self.transient_backoff_s = transient_backoff_s

    async def execute(
        self,
        call: ToolCallRequest,
        *,
        parent_span_id: str | None = None,
        cancel: CancellationToken | None = None,
        budget: Budget | None = None,
        session_state: dict[str, Any] | None = None,
    ) -> ToolResult:
        token = cancel or CancellationToken()
        token.raise_if_cancelled()

        t0 = time.monotonic()
        with self.tracer.span(
            "tool",
            parent_span_id=parent_span_id,
            tool=call.name,
            tool_call_id=call.id,
            arguments=call.arguments,
        ) as span:
            spec = self.registry.get(call.name)
            if spec is None:
                err_msg = f"Unknown tool: {call.name}"
                span.attributes.update({"status": "validation_error", "error_kind": "validation"})
                return ToolResult(
                    ok=False,
                    output=err_msg,
                    error_kind=ToolErrorKind.VALIDATION.value,
                    error_message=err_msg,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )

            # 1. Schema validation (class 1 error: return to model for self-repair)
            try:
                validated_args = spec.args_model.model_validate(call.arguments)
            except ValidationError as exc:
                err_msg = f"Invalid arguments for {call.name}: {exc}"
                span.attributes.update({"status": "validation_error", "error_kind": "validation"})
                return ToolResult(
                    ok=False,
                    output=err_msg,
                    error_kind=ToolErrorKind.VALIDATION.value,
                    error_message=err_msg,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )

            # 2. Permission guardrail check (class 3 error: hard deny / escalate)
            decision = self.permissions.evaluate(spec, validated_args.model_dump(), session_state)
            if decision.decision == "deny":
                self.tracer.emit(
                    "permission.denied",
                    parent_span_id=span.id,
                    tool=call.name,
                    rule_name=decision.rule_name,
                    reason=decision.reason,
                )
                err_msg = f"Permission denied by {decision.rule_name}: {decision.reason}"
                span.attributes.update({"status": "permission_denied", "error_kind": "fatal"})
                return ToolResult(
                    ok=False,
                    output=err_msg,
                    error_kind=ToolErrorKind.FATAL.value,
                    error_message=err_msg,
                    escalate=True,
                    duration_ms=int((time.monotonic() - t0) * 1000),
                )

            # 3. Execute with timeout, cancellation propagation, and transient backoff retry
            ctx = ToolContext(
                tracer=self.tracer,
                parent_span_id=span.id,
                cancel=token.child(),
                budget=budget,
                session_state=session_state if session_state is not None else {},
            )

            attempt = 0
            while True:
                token.raise_if_cancelled()
                try:
                    result = await self._run_with_timeout_and_cancel(
                        spec.handler(validated_args, ctx),
                        timeout_s=spec.timeout_s,
                        cancel=token,
                    )
                    result.retries_used = attempt
                    result.duration_ms = int((time.monotonic() - t0) * 1000)
                    span.attributes.update(
                        {
                            "status": "success" if result.ok else f"error:{result.error_kind}",
                            "retries_used": attempt,
                        }
                    )
                    return result

                except CancelledError:
                    span.attributes.update({"status": "cancelled"})
                    raise

                except asyncio.TimeoutError:
                    if attempt < self.transient_max_retries:
                        attempt += 1
                        self.tracer.emit(
                            "tool.retry",
                            parent_span_id=span.id,
                            tool=call.name,
                            attempt=attempt,
                            reason="timeout",
                        )
                        await asyncio.sleep(self.transient_backoff_s * attempt)
                        continue
                    err_msg = f"Tool {call.name} timed out after {spec.timeout_s}s ({attempt} retries)"
                    span.attributes.update({"status": "transient_exhausted", "error_kind": "transient"})
                    return ToolResult(
                        ok=False,
                        output=err_msg,
                        error_kind=ToolErrorKind.TRANSIENT.value,
                        error_message=err_msg,
                        retries_used=attempt,
                        duration_ms=int((time.monotonic() - t0) * 1000),
                        escalate=True,
                    )

                except ToolExecutionError as exc:
                    if exc.kind == ToolErrorKind.TRANSIENT and attempt < self.transient_max_retries:
                        attempt += 1
                        self.tracer.emit(
                            "tool.retry",
                            parent_span_id=span.id,
                            tool=call.name,
                            attempt=attempt,
                            reason=exc.message,
                        )
                        await asyncio.sleep(self.transient_backoff_s * attempt)
                        continue
                    span.attributes.update(
                        {
                            "status": f"error:{exc.kind.value}",
                            "error_kind": exc.kind.value,
                            "retries_used": attempt,
                        }
                    )
                    return ToolResult(
                        ok=False,
                        output=exc.message,
                        data=exc.details,
                        error_kind=exc.kind.value,
                        error_message=exc.message,
                        retries_used=attempt,
                        duration_ms=int((time.monotonic() - t0) * 1000),
                        escalate=(exc.kind != ToolErrorKind.VALIDATION),
                    )

                except Exception as exc:
                    err_msg = f"Unexpected fatal error in tool {call.name}: {type(exc).__name__}: {exc}"
                    span.attributes.update({"status": "fatal_exception", "error_kind": "fatal"})
                    return ToolResult(
                        ok=False,
                        output=err_msg,
                        error_kind=ToolErrorKind.FATAL.value,
                        error_message=err_msg,
                        retries_used=attempt,
                        duration_ms=int((time.monotonic() - t0) * 1000),
                        escalate=True,
                    )

    @staticmethod
    async def _run_with_timeout_and_cancel(
        coro: Any,
        *,
        timeout_s: float,
        cancel: CancellationToken,
    ) -> ToolResult:
        work_task = asyncio.create_task(coro)
        cancel_task = asyncio.create_task(cancel.wait_cancelled())
        try:
            done, pending = await asyncio.wait(
                {work_task, cancel_task},
                timeout=timeout_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                work_task.cancel()
                cancel_task.cancel()
                raise asyncio.TimeoutError()
            if cancel_task in done:
                work_task.cancel()
                try:
                    await work_task
                except asyncio.CancelledError:
                    pass
                raise CancelledError(cancel.reason or "cancelled")
            cancel_task.cancel()
            return await work_task
        finally:
            for t in (work_task, cancel_task):
                if not t.done():
                    t.cancel()
