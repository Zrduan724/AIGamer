from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel, Field

from core.budget import Budget, CancellationToken
from core.config import ContextConfig
from core.context import ContextEngine
from core.events import EventTracer
from core.loop import run_agent
from core.session import Session
from domains.coding.domain import create_coding_domain
from domains.game.controller.jev_client import JevBox
from domains.game.domain import create_live_autonomous_game_domain
from domains.game.env.scrcpy_client import ScrcpyFrame
from domains.game.policies.rules import game_high_risk_permission_rule
from models.base import Message, ModelResponse
from models.llm.scripted import ScriptedModelAdapter, make_tool_call
from storage.blob_store import BlobStore
from storage.session_store import SessionStore, SqliteMemoryProvider
from storage.trace_store import TraceStore
from tools.errors import ToolTransientError
from tools.permissions import PermissionDecision, PermissionPolicy
from tools.registry import ToolRegistry
from tools.runtime import ToolRuntime
from tools.schema import ToolContext, ToolResult, ToolSpec


class AddArgs(BaseModel):
    a: int = Field(ge=0)
    b: int = Field(ge=0)


class EmptyArgs(BaseModel):
    pass


class _DummyScrcpy:
    screen_width = 496
    screen_height = 1080

    def __init__(self) -> None:
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
        bgr = np.full((1080, 496, 3), 90, dtype=np.uint8)
        return ScrcpyFrame(bgr=bgr, width=496, height=1080, timestamp=0.0, frame_index=1)

    def tap(self, x: int, y: int, **_: Any) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **_: Any) -> None:
        self.swipes.append((x1, y1, x2, y2))


class _DummyJev:
    model = "jev-test"

    async def check_state(self, **_: Any) -> tuple[dict[str, float], int]:
        return {"town_overworld": 0.92, "modal_popup": 0.05}, 30

    async def locate_box(self, **_: Any) -> dict[str, Any]:
        return {
            "visible_prob": 0.9,
            "risky_prob": 0.01,
            "target_box": JevBox(left=0.45, top=0.45, right=0.55, bottom=0.55, confidence=0.9),
            "decide_ms": 30,
        }

    async def check_popup(self, **_: Any) -> dict[str, Any]:
        return {"blocking_prob": 0.05, "close_box": None, "decide_ms": 30}

    async def check_condition(self, **_: Any) -> dict[str, Any]:
        return {"prob": 0.9, "decide_ms": 30}

    async def pick_open_direction(self, **_: Any) -> dict[str, Any]:
        return {"direction": "move_E", "confidence": 0.9, "probabilities": {"move_E": 0.9}, "decide_ms": 30}


# =====================================================================
# Core Runtime: Errors, Retries, Permissions, Spans, Cancellation, Budget
# =====================================================================


@pytest.mark.asyncio
async def test_core_loop_errors_retries_permissions_and_spans(tmp_path: Path) -> None:
    attempts = {"flaky": 0}

    async def handle_add(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, AddArgs)
        return ToolResult(ok=True, output=str(args.a + args.b))

    async def handle_flaky(args: BaseModel, ctx: ToolContext) -> ToolResult:
        attempts["flaky"] += 1
        if attempts["flaky"] == 1:
            raise ToolTransientError("ADB socket temporarily unavailable")
        return ToolResult(ok=True, output="recovered_on_retry")

    async def handle_danger(args: BaseModel, ctx: ToolContext) -> ToolResult:
        return ToolResult(ok=True, output="should_not_execute")

    registry = ToolRegistry()
    registry.register(ToolSpec(name="add", description="add", args_model=AddArgs, handler=handle_add))
    registry.register(ToolSpec(name="flaky", description="flaky", args_model=EmptyArgs, handler=handle_flaky))
    registry.register(ToolSpec(name="danger", description="danger", args_model=EmptyArgs, handler=handle_danger, risk_level="high_risk"))

    def deny_high_risk(tool: ToolSpec, args: dict[str, Any], state: dict[str, Any]) -> PermissionDecision | None:
        if tool.risk_level == "high_risk":
            return PermissionDecision(decision="deny", reason="high risk blocked", rule_name="test_guard")
        return None

    trace_store = TraceStore(tmp_path / "traces")
    tracer = EventTracer(trace_id="t_core")
    tracer.add_sink(trace_store.create_sink("t_core"))
    runtime = ToolRuntime(
        registry,
        tracer,
        permissions=PermissionPolicy([deny_high_risk]),
        transient_max_retries=2,
        transient_backoff_s=0.01,
    )

    model = ScriptedModelAdapter(
        [
            ModelResponse(model_name="m", text="bad args", tool_calls=[make_tool_call("c1", "add", a=-1, b=2)]),
            ModelResponse(
                model_name="m",
                text="retry and test",
                tool_calls=[
                    make_tool_call("c2", "add", a=3, b=4),
                    make_tool_call("c3", "flaky"),
                    make_tool_call("c4", "danger"),
                ],
            ),
            ModelResponse(model_name="m", text="All done: 3+4=7, flaky recovered, danger blocked."),
        ],
        simulated_latency_ms=1,
    )

    res = await run_agent(
        "Test core runtime",
        session=Session(domain="generic"),
        model=model,
        context_builder=ContextEngine(system_prompt="You are a test agent."),
        tool_runtime=runtime,
        tracer=tracer,
        budget=Budget(max_steps=10),
    )

    assert res.session.status == "completed"
    assert attempts["flaky"] == 2
    tool_events = [e for e in res.session.events if e.kind == "tool_result"]
    assert tool_events[0].metadata["error_kind"] == "validation"
    assert tool_events[1].metadata["ok"] is True
    assert tool_events[2].metadata["ok"] is True
    assert tool_events[3].metadata["error_kind"] == "fatal"

    records = TraceStore.load_jsonl(trace_store.path_for("t_core"))
    root_starts = [r for r in records if r["type"] == "task.started"]
    assert len(root_starts) == 1
    root_span_id = root_starts[0]["span_id"]
    assert any(r.get("parent_span_id") == root_span_id and r["type"] == "tool.started" for r in records)
    assert any(r["type"] == "tool.retry" for r in records)
    assert any(r["type"] == "permission.denied" for r in records)


@pytest.mark.asyncio
async def test_cascading_cancellation_and_budget_guard() -> None:
    cancel = CancellationToken()

    async def slow_tool(args: BaseModel, ctx: ToolContext) -> ToolResult:
        for _ in range(50):
            ctx.cancel.raise_if_cancelled()
            await asyncio.sleep(0.01)
        return ToolResult(ok=True, output="done")

    registry = ToolRegistry()
    registry.register(ToolSpec(name="slow", description="slow", args_model=EmptyArgs, handler=slow_tool))
    tracer = EventTracer(trace_id="t_cancel")
    runtime = ToolRuntime(registry, tracer)

    model = ScriptedModelAdapter(
        [ModelResponse(model_name="m", text="running slow", tool_calls=[make_tool_call("c1", "slow")])],
        simulated_latency_ms=1,
    )

    async def trigger_cancel() -> None:
        await asyncio.sleep(0.04)
        cancel.cancel("ctrl_c")

    canceller = asyncio.create_task(trigger_cancel())
    res = await run_agent(
        "Cancel me",
        session=Session(),
        model=model,
        context_builder=ContextEngine(system_prompt="test"),
        tool_runtime=runtime,
        tracer=tracer,
        cancel=cancel,
    )
    await canceller
    assert res.session.status == "cancelled"
    assert "ctrl_c" in (res.session.error or "")

    loop_model = ScriptedModelAdapter(
        lambda msgs, tools, idx: ModelResponse(
            model_name="m",
            text=f"step {idx}",
            tool_calls=[make_tool_call(f"c{idx}", "add", a=1, b=1)],
        ),
        simulated_latency_ms=0,
    )
    registry2 = ToolRegistry()
    registry2.register(
        ToolSpec(
            name="add",
            description="add",
            args_model=AddArgs,
            handler=lambda a, c: asyncio.sleep(0, result=ToolResult(ok=True, output="2")),
        )
    )
    res2 = await run_agent(
        "Exhaust budget",
        session=Session(),
        model=loop_model,
        context_builder=ContextEngine(system_prompt="test"),
        tool_runtime=ToolRuntime(registry2, EventTracer()),
        tracer=EventTracer(),
        budget=Budget(max_steps=3),
    )
    assert res2.session.status == "budget_exceeded"
    assert res2.session.step == 3


# =====================================================================
# Live Game High-Risk Permission Guardrail (tap_ui & delegate_task)
# =====================================================================


@pytest.mark.asyncio
async def test_live_game_high_risk_guardrail_blocks_recharge_and_dismantle(tmp_path: Path) -> None:
    dom = create_live_autonomous_game_domain(
        scrcpy_client=_DummyScrcpy(),  # type: ignore[arg-type]
        jev_client=_DummyJev(),  # type: ignore[arg-type]
        blob_store=BlobStore(tmp_path / "blobs"),
    )
    registry = ToolRegistry()
    dom.register_into(registry)
    runtime = ToolRuntime(
        registry,
        EventTracer(),
        permissions=PermissionPolicy([game_high_risk_permission_rule]),
    )

    deny_tap = await runtime.execute(
        make_tool_call("t1", "tap_ui", x_norm=0.5, y_norm=0.5, reason="购买钻石 648礼包")
    )
    assert not deny_tap.ok
    assert deny_tap.error_kind == "fatal"

    deny_deleg = await runtime.execute(
        make_tool_call(
            "t2",
            "delegate_task",
            objective="Dismantle mythic gear",
            target_description="分解 button",
            completion_criteria="done",
        )
    )
    assert not deny_deleg.ok
    assert deny_deleg.error_kind == "fatal"

    allow_tap = await runtime.execute(
        make_tool_call("t3", "tap_ui", x_norm=0.5, y_norm=0.5, reason="tap close X", settle_seconds=0.15)
    )
    assert allow_tap.ok


# =====================================================================
# Context Engineering: 50+ Steps Bounded Tokens, Visual Window & Cache Hit
# =====================================================================


@pytest.mark.asyncio
async def test_long_horizon_50_steps_bounded_tokens_and_visual_window(tmp_path: Path) -> None:
    dom = create_live_autonomous_game_domain(
        scrcpy_client=_DummyScrcpy(),  # type: ignore[arg-type]
        jev_client=_DummyJev(),  # type: ignore[arg-type]
        blob_store=BlobStore(tmp_path / "blobs"),
    )
    registry = ToolRegistry()
    dom.register_into(registry)
    tracer = EventTracer()
    runtime = ToolRuntime(registry, tracer, permissions=PermissionPolicy(dom.permission_rules))
    ctx_engine = ContextEngine(
        system_prompt=dom.instructions,
        static_rules=dom.static_rules,
        config=ContextConfig(
            max_image_frames=2,
            compact_threshold_messages=16,
            keep_recent_messages=8,
            enable_prompt_cache_layout=True,
        ),
    )

    def fifty_step_policy(messages: list[Message], tools: Any, idx: int) -> ModelResponse:
        if idx >= 52:
            return ModelResponse(model_name="long-s2", text="Completed 52-step long horizon run.")
        return ModelResponse(
            model_name="long-s2",
            text=f"Step {idx}",
            tool_calls=[
                make_tool_call(f"s_{idx}", "atomic_swipe", x1_norm=0.7, y1_norm=0.5, x2_norm=0.3, y2_norm=0.5, duration_ms=80)
            ],
        )

    model = ScriptedModelAdapter(fifty_step_policy, name="long-s2", simulated_latency_ms=0)
    res = await run_agent(
        "Run 50+ steps daily loop",
        session=Session(domain="game_live"),
        model=model,
        context_builder=ctx_engine,
        tool_runtime=runtime,
        tracer=tracer,
        budget=Budget(max_steps=60, max_wall_seconds=60.0),
    )

    assert res.session.status == "completed"
    assert res.session.step >= 52
    assert max(m.retained_images for m in ctx_engine.history_metrics) <= 2
    assert any(m.folded_images > 0 for m in ctx_engine.history_metrics)
    assert any(m.compacted_events > 0 for m in ctx_engine.history_metrics)
    mid_tokens = ctx_engine.history_metrics[20].estimated_tokens
    end_tokens = ctx_engine.history_metrics[-1].estimated_tokens
    assert end_tokens < mid_tokens * 1.6
    cache_hits = sum(1 for c in model.recorded_calls if c["cache_hit"])
    assert cache_hits >= 50


# =====================================================================
# Session Checkpoint Resume & SQLite Memory Provider
# =====================================================================


@pytest.mark.asyncio
async def test_session_resume_and_sqlite_memory(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "harness.db")
    dom = create_live_autonomous_game_domain(
        scrcpy_client=_DummyScrcpy(),  # type: ignore[arg-type]
        jev_client=_DummyJev(),  # type: ignore[arg-type]
        blob_store=BlobStore(tmp_path / "blobs"),
    )
    registry = ToolRegistry()
    dom.register_into(registry)
    rt = ToolRuntime(registry, EventTracer(), permissions=PermissionPolicy(dom.permission_rules))

    session = Session(domain="game_live")
    cancel = CancellationToken()

    def step_hook(step_n: int, sess: Session) -> None:
        if step_n == 1:
            cancel.cancel("simulated_restart")

    res_part1 = await run_agent(
        "Resumable task",
        session=session,
        model=ScriptedModelAdapter(
            [
                ModelResponse(model_name="m", text="step 1", tool_calls=[make_tool_call("o1", "observe_screen")]),
                ModelResponse(model_name="m", text="never reached before restart"),
            ],
            simulated_latency_ms=0,
        ),
        context_builder=ContextEngine(system_prompt=dom.instructions),
        tool_runtime=rt,
        tracer=EventTracer(),
        cancel=cancel,
        checkpoint_hook=store,
        on_step=step_hook,
    )
    assert res_part1.session.status == "cancelled"

    restored = store.load(session.session_id)
    assert restored is not None
    assert len(restored.events) == 3

    res_part2 = await run_agent(
        "Resumable task",
        session=restored,
        model=ScriptedModelAdapter(
            [ModelResponse(model_name="m", text="Resumed cleanly and completed.")],
            simulated_latency_ms=0,
        ),
        context_builder=ContextEngine(system_prompt=dom.instructions),
        tool_runtime=rt,
        tracer=EventTracer(),
        memory=SqliteMemoryProvider(store),
        checkpoint_hook=store,
    )
    assert res_part2.session.status == "completed"
    assert "Resumed cleanly" in res_part2.session.final_output
    assert len(store.search_memory("Resumable", domain="game_live")) >= 1


# =====================================================================
# Generalization: Second Domain (Coding) Reusing core/loop.py Unchanged
# =====================================================================


@pytest.mark.asyncio
async def test_coding_domain_reuses_core_loop_without_changes(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    domain = create_coding_domain(workspace)
    registry = ToolRegistry()
    domain.register_into(registry)

    tracer = EventTracer(trace_id="t_coding")
    runtime = ToolRuntime(registry, tracer, permissions=PermissionPolicy(domain.permission_rules))
    model = ScriptedModelAdapter(
        [
            ModelResponse(
                model_name="coding-s2",
                text="Write a python script",
                tool_calls=[
                    make_tool_call("w1", "write_file", path="calc.py", content="print(21 * 2)\n"),
                ],
            ),
            ModelResponse(
                model_name="coding-s2",
                text="Attempt dangerous command (must be blocked) and safe command",
                tool_calls=[
                    make_tool_call("s1", "run_shell", command="rm -rf /"),
                    make_tool_call("s2", "read_file", path="calc.py"),
                ],
            ),
            ModelResponse(model_name="coding-s2", text="Coding task finished safely."),
        ],
        simulated_latency_ms=1,
    )

    res = await run_agent(
        "Create calc.py and verify it",
        session=Session(domain="coding"),
        model=model,
        context_builder=ContextEngine(system_prompt=domain.instructions, static_rules=domain.static_rules),
        tool_runtime=runtime,
        tracer=tracer,
        budget=Budget(max_steps=10),
    )

    assert res.session.status == "completed"
    assert (workspace / "calc.py").read_text(encoding="utf-8") == "print(21 * 2)\n"
    tool_results = [e for e in res.session.events if e.kind == "tool_result"]
    assert tool_results[0].metadata["ok"] is True
    assert tool_results[1].metadata["error_kind"] == "fatal"
    assert tool_results[2].metadata["ok"] is True
