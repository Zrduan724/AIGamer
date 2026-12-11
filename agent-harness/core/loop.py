from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

from core.budget import Budget, BudgetExceededError, CancellationToken, CancelledError
from core.context import ContextEngine
from core.events import EventTracer
from core.session import Session
from models.base import ModelAdapter, ModelResponse
from tools.runtime import ToolRuntime


class MemoryProvider(Protocol):
    def retrieve_context(self, task: str, *, domain: str) -> str: ...
    def record_experience(self, session: Session, *, summary: str) -> None: ...


class SessionCheckpointHook(Protocol):
    def save(self, session: Session) -> None: ...


@dataclass
class AgentRunResult:
    session: Session
    final_response: ModelResponse | None
    budget_summary: dict[str, float | int]
    trace_id: str


async def run_agent(
    task: str,
    *,
    session: Session,
    model: ModelAdapter,
    context_builder: ContextEngine,
    tool_runtime: ToolRuntime,
    tracer: EventTracer,
    budget: Budget | None = None,
    cancel: CancellationToken | None = None,
    memory: MemoryProvider | None = None,
    checkpoint_hook: SessionCheckpointHook | None = None,
    initial_image_refs: list[str] | None = None,
    on_step: Callable[[int, Session], None] | None = None,
) -> AgentRunResult:
    """
    Minimal, domain-agnostic System Two Agent Loop (Section 05).
    Drives observation -> reasoning -> tool execution -> budget/cancel guards -> convergence.
    Works unchanged across Game, Coding, and Browser domains.
    """
    active_budget = budget or Budget()
    active_cancel = cancel or CancellationToken()
    last_response: ModelResponse | None = None

    with tracer.span(
        "agent.run",
        start_event="task.started",
        end_event="task.completed",
        task=task,
        session_id=session.session_id,
        domain=session.domain,
    ) as root_span:
        if not session.events:
            session.add_user_message(task, image_refs=initial_image_refs)
        elif session.status != "running":
            session.status = "running"
            session.finished = False

        memory_context = (
            memory.retrieve_context(task, domain=session.domain) if memory is not None else ""
        )

        try:
            while not session.finished:
                active_cancel.raise_if_cancelled()
                active_budget.check_step_and_cost()
                step_num = active_budget.consume_step()
                session.step = step_num

                messages = context_builder.build(session, memory_context=memory_context)
                context_snapshot = session.state.pop("_last_context_snapshot", None)
                response = await model.generate(
                    messages=messages,
                    tools=tool_runtime.registry.schemas(),
                    span_id=root_span.id,
                )
                last_response = response
                active_budget.record(response.usage)
                session.append_model_response(response)

                model_payload: dict[str, Any] = {
                    "step": step_num,
                    "model": response.model_name,
                    "duration_ms": response.latency_ms,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "cached_input_tokens": response.usage.cached_input_tokens,
                    "cost_usd": response.usage.cost_usd,
                    "stop_reason": response.stop_reason,
                    "tool_calls": [c.name for c in response.tool_calls],
                    "tool_call_details": [
                        {"id": c.id, "name": c.name, "arguments": c.arguments}
                        for c in response.tool_calls
                    ],
                    "thinking": response.thinking,
                    "text": response.text,
                    "text_preview": response.text[:160],
                }
                if context_snapshot is not None:
                    model_payload["context_snapshot"] = context_snapshot
                tracer.emit("model.completed", parent_span_id=root_span.id, **model_payload)

                if not response.tool_calls:
                    ws = session.state.get("sash_working_state")
                    plan_items = (
                        ws.get("plan")
                        if isinstance(ws, dict)
                        else getattr(ws, "plan", None)
                    )
                    has_unfinished_plan = isinstance(plan_items, list) and any(
                        (s.get("status") if isinstance(s, dict) else getattr(s, "status", None))
                        in ("pending", "in_progress")
                        for s in plan_items
                    )
                    min_wall_s = float(session.state.get("min_run_seconds", 0.0) or 0.0)
                    elapsed_s = active_budget.elapsed_seconds
                    below_min_duration = min_wall_s > 0.0 and elapsed_s < min_wall_s
                    if below_min_duration:
                        remaining_s = int(round(min_wall_s - elapsed_s))
                        session.add_user_message(
                            f"[System Timer] Continuous play session is still active: "
                            f"elapsed={int(elapsed_s)}s / target={int(min_wall_s)}s "
                            f"({remaining_s}s remaining). Keep progressing the game autonomously "
                            f"(advance main quests/tasks, unlock/upgrade buildings, collect resources, "
                            f"recruit/heal survivors, claim free rewards) and emit your next tool call now."
                        )
                        continue
                    no_call_retries = int(session.state.get("_empty_response_retries", 0))
                    if (not response.text.strip() or has_unfinished_plan) and no_call_retries < 2:
                        session.state["_empty_response_retries"] = no_call_retries + 1
                        session.add_user_message(
                            "[System] Your last message contained no tool call even though checklist items "
                            "are still pending/in_progress (likely truncated mid-turn). Emit the next tool "
                            "call now, or mark remaining items completed/skipped if the task is truly finished."
                        )
                        continue
                    session.mark_finished(status="completed", final_output=response.text)
                    break
                session.state["_empty_response_retries"] = 0

                for call in response.tool_calls:
                    active_cancel.raise_if_cancelled()
                    session.state["event_count"] = len(session.events)
                    result = await tool_runtime.execute(
                        call,
                        parent_span_id=root_span.id,
                        cancel=active_cancel,
                        budget=active_budget,
                        session_state=session.state,
                    )
                    session.append_tool_result(call.id, call.name, result)

                if checkpoint_hook is not None:
                    checkpoint_hook.save(session)
                if on_step is not None:
                    on_step(step_num, session)

        except CancelledError as exc:
            session.mark_finished(status="cancelled", error=str(exc))
            root_span.attributes.update({"status": "cancelled", "reason": exc.reason})
        except BudgetExceededError as exc:
            session.mark_finished(status="budget_exceeded", error=str(exc))
            root_span.attributes.update({"status": "budget_exceeded", "reason": str(exc)})
        except Exception as exc:
            session.mark_finished(status="failed", error=f"{type(exc).__name__}: {exc}")
            root_span.attributes.update({"status": "failed", "error": str(exc)})
            raise
        finally:
            if checkpoint_hook is not None:
                checkpoint_hook.save(session)
            if memory is not None and session.status == "completed":
                memory.record_experience(
                    session,
                    summary=session.final_output or f"Completed {task} in {session.step} steps",
                )
            root_span.attributes.update(active_budget.summary())

    return AgentRunResult(
        session=session,
        final_response=last_response,
        budget_summary=active_budget.summary(),
        trace_id=tracer.trace_id,
    )
