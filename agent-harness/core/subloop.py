from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.budget import Budget, BudgetExceededError, CancellationToken, CancelledError
from core.events import EventTracer


class SubLoopStepOutcome(BaseModel):
    """Outcome of one inner-loop tick."""

    status: Literal["continue", "done", "abort", "escalate"] = "continue"
    action: str = ""
    summary: str = ""
    reason: str = ""
    screenshot_ref: str | None = None
    timings_ms: dict[str, int] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SubLoopResult(BaseModel):
    """Compact summary returned to the outer System Two loop (isolates inner-loop noise)."""

    status: Literal["success", "escalated", "aborted", "timeout", "max_steps", "cancelled"]
    steps: int = 0
    duration_ms: int = 0
    reason: str = ""
    summary: str = ""
    final_screenshot_ref: str | None = None
    verification_tier: str | None = None
    verification_passed: bool | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class SubLoopExecutor(ABC):
    """Domain-agnostic delegated subloop protocol (budget, timeout, cancellation, span bubbling)."""

    name: str = "subloop"

    @abstractmethod
    async def step(
        self,
        step_index: int,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> SubLoopStepOutcome:
        ...

    async def verify_completion(
        self,
        last_outcome: SubLoopStepOutcome,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> tuple[bool, str, str]:
        """Return (passed, tier_name, detail)."""
        return True, "default", "No custom verifier configured"

    def build_summary(
        self,
        status: str,
        steps: int,
        reason: str,
        outcomes: list[SubLoopStepOutcome],
    ) -> str:
        actions = [o.action for o in outcomes if o.action]
        tail = " -> ".join(actions[-6:])
        return f"SubLoop({self.name}) {status} in {steps} steps ({reason}). Recent actions: [{tail}]"


async def run_subloop(
    executor: SubLoopExecutor,
    *,
    tracer: EventTracer,
    parent_span_id: str | None,
    cancel: CancellationToken,
    max_steps: int = 30,
    timeout_seconds: float = 60.0,
    parent_budget: Budget | None = None,
    attributes: dict[str, Any] | None = None,
) -> SubLoopResult:
    """Execute any SubLoopExecutor with nested Span tracking and cascading cancellation."""
    t0 = time.monotonic()
    sub_cancel = cancel.child()
    sub_budget = (
        parent_budget.child_budget(max_steps=max_steps, max_wall_seconds=timeout_seconds)
        if parent_budget is not None
        else Budget(max_steps=max_steps, max_wall_seconds=timeout_seconds)
    )

    outcomes: list[SubLoopStepOutcome] = []
    last_screenshot: str | None = None

    with tracer.span(
        f"subloop.{executor.name}",
        parent_span_id=parent_span_id,
        **(attributes or {}),
    ) as span:
        try:
            for step_idx in range(1, max_steps + 1):
                sub_cancel.raise_if_cancelled()
                try:
                    sub_budget.check_step_and_cost()
                except BudgetExceededError as exc:
                    status = "timeout" if exc.dimension == "wall_seconds" else "max_steps"
                    dur = int((time.monotonic() - t0) * 1000)
                    span.attributes.update({"status": status, "steps": len(outcomes)})
                    return SubLoopResult(
                        status=status,
                        steps=len(outcomes),
                        duration_ms=dur,
                        reason=str(exc),
                        summary=executor.build_summary(status, len(outcomes), str(exc), outcomes),
                        final_screenshot_ref=last_screenshot,
                    )

                sub_budget.consume_step()
                outcome = await executor.step(
                    step_idx,
                    tracer=tracer,
                    parent_span_id=span.id,
                    cancel=sub_cancel,
                )
                outcomes.append(outcome)
                if outcome.screenshot_ref:
                    last_screenshot = outcome.screenshot_ref
                tracer.emit(
                    "subloop.step",
                    parent_span_id=span.id,
                    controller=executor.name,
                    step=step_idx,
                    status=outcome.status,
                    action=outcome.action,
                    reason=outcome.reason,
                    timings_ms=outcome.timings_ms,
                    metadata=outcome.metadata,
                )

                if outcome.status == "done":
                    passed, tier, detail = await executor.verify_completion(
                        outcome,
                        tracer=tracer,
                        parent_span_id=span.id,
                        cancel=sub_cancel,
                    )
                    tracer.emit(
                        "controller.verified",
                        parent_span_id=span.id,
                        tier=tier,
                        passed=passed,
                        detail=detail,
                        screenshot_ref=last_screenshot,
                    )
                    dur = int((time.monotonic() - t0) * 1000)
                    if passed:
                        effective_reason = (
                            outcome.reason
                            if (detail == "No custom verifier configured" and outcome.reason)
                            else (detail or outcome.reason or "verified")
                        )
                        span.attributes.update({"status": "success", "steps": step_idx})
                        return SubLoopResult(
                            status="success",
                            steps=step_idx,
                            duration_ms=dur,
                            reason=effective_reason,
                            summary=executor.build_summary("success", step_idx, effective_reason, outcomes),
                            final_screenshot_ref=last_screenshot,
                            verification_tier=tier,
                            verification_passed=True,
                        )
                    span.attributes.update({"status": "escalated", "steps": step_idx})
                    return SubLoopResult(
                        status="escalated",
                        steps=step_idx,
                        duration_ms=dur,
                        reason=f"completion_unverified: {detail}",
                        summary=executor.build_summary(
                            "escalated", step_idx, f"completion_unverified: {detail}", outcomes
                        ),
                        final_screenshot_ref=last_screenshot,
                        verification_tier=tier,
                        verification_passed=False,
                    )

                if outcome.status == "abort":
                    dur = int((time.monotonic() - t0) * 1000)
                    span.attributes.update({"status": "aborted", "steps": step_idx})
                    return SubLoopResult(
                        status="aborted",
                        steps=step_idx,
                        duration_ms=dur,
                        reason=outcome.reason or "controller_abort",
                        summary=executor.build_summary(
                            "aborted", step_idx, outcome.reason or "controller_abort", outcomes
                        ),
                        final_screenshot_ref=last_screenshot,
                    )

                if outcome.status == "escalate":
                    dur = int((time.monotonic() - t0) * 1000)
                    span.attributes.update({"status": "escalated", "steps": step_idx})
                    return SubLoopResult(
                        status="escalated",
                        steps=step_idx,
                        duration_ms=dur,
                        reason=outcome.reason or "escalated",
                        summary=executor.build_summary(
                            "escalated", step_idx, outcome.reason or "escalated", outcomes
                        ),
                        final_screenshot_ref=last_screenshot,
                    )

            dur = int((time.monotonic() - t0) * 1000)
            span.attributes.update({"status": "max_steps", "steps": len(outcomes)})
            return SubLoopResult(
                status="max_steps",
                steps=len(outcomes),
                duration_ms=dur,
                reason="max_steps_exceeded",
                summary=executor.build_summary(
                    "max_steps", len(outcomes), "max_steps_exceeded", outcomes
                ),
                final_screenshot_ref=last_screenshot,
            )

        except CancelledError as exc:
            dur = int((time.monotonic() - t0) * 1000)
            span.attributes.update({"status": "cancelled", "steps": len(outcomes)})
            return SubLoopResult(
                status="cancelled",
                steps=len(outcomes),
                duration_ms=dur,
                reason=exc.reason,
                summary=executor.build_summary("cancelled", len(outcomes), exc.reason, outcomes),
                final_screenshot_ref=last_screenshot,
            )
