from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from core.budget import Budget, CancellationToken
from core.config import ContextConfig
from core.context import ContextEngine
from core.events import EventTracer
from core.loop import run_agent
from core.session import Session
from domains.coding.domain import create_coding_domain
from domains.game.controller.decision_model import DecisionModel, HeuristicFastDecisionModel, SystemOneDecision
from domains.game.controller.specification import (
    ControllerSpecification,
    build_navigate_alliance_spec,
)
from domains.game.controller.verifier import TwoTierVerifier
from domains.game.domain import create_game_domain
from domains.game.env.android import SimulatedIdleGameEnv
from domains.game.perception.grounding import PerceptionPipeline
from domains.game.perception.observation import Observation
from evals.offline_frames.dataset import build_offline_frame_dataset, evaluate_offline_frames
from evals.runner import attribute_failure, run_navigate_poc_benchmark
from evals.trace_viewer import render_trace_html
from models.base import Message, ModelResponse
from models.llm.scripted import ScriptedModelAdapter, make_tool_call
from storage.blob_store import BlobStore
from storage.session_store import SessionStore, SqliteMemoryProvider
from storage.trace_store import TraceStore
from tools.errors import ToolFatalError, ToolTransientError
from tools.permissions import PermissionDecision, PermissionPolicy
from tools.registry import ToolRegistry
from tools.runtime import ToolRuntime
from tools.schema import ToolContext, ToolResult, ToolSpec


# =====================================================================
# Phase 1: Minimal Core (Loop, Tool Runtime 3 Error Kinds, Budget, Cancel, Span Trace)
# =====================================================================


class AddArgs(BaseModel):
    a: int = Field(ge=0)
    b: int = Field(ge=0)


class EmptyArgs(BaseModel):
    pass


@pytest.mark.asyncio
async def test_phase1_core_loop_errors_retries_permissions_and_spans(tmp_path: Path) -> None:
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
    tracer = EventTracer(trace_id="t_phase1")
    tracer.add_sink(trace_store.create_sink("t_phase1"))
    runtime = ToolRuntime(
        registry,
        tracer,
        permissions=PermissionPolicy([deny_high_risk]),
        transient_max_retries=2,
        transient_backoff_s=0.01,
    )

    model = ScriptedModelAdapter(
        [
            # 1. Trigger validation error (a=-1) -> model self-repairs next turn
            ModelResponse(model_name="m", text="bad args", tool_calls=[make_tool_call("c1", "add", a=-1, b=2)]),
            # 2. Valid call + flaky transient call + denied high-risk call
            ModelResponse(
                model_name="m",
                text="retry and test",
                tool_calls=[
                    make_tool_call("c2", "add", a=3, b=4),
                    make_tool_call("c3", "flaky"),
                    make_tool_call("c4", "danger"),
                ],
            ),
            # 3. Converge
            ModelResponse(model_name="m", text="All done: 3+4=7, flaky recovered, danger blocked."),
        ],
        simulated_latency_ms=1,
    )

    ctx_engine = ContextEngine(system_prompt="You are a test agent.")
    session = Session(domain="generic")
    res = await run_agent(
        "Test core runtime",
        session=session,
        model=model,
        context_builder=ctx_engine,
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

    # Verify nested span parent_span_id linkage in JSONL
    records = TraceStore.load_jsonl(trace_store.path_for("t_phase1"))
    root_starts = [r for r in records if r["type"] == "task.started"]
    assert len(root_starts) == 1
    root_span_id = root_starts[0]["span_id"]
    assert any(r.get("parent_span_id") == root_span_id and r["type"] == "tool.started" for r in records)
    assert any(r["type"] == "tool.retry" for r in records)
    assert any(r["type"] == "permission.denied" for r in records)


@pytest.mark.asyncio
async def test_phase1_cascading_cancellation_and_budget_guard(tmp_path: Path) -> None:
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

    # Budget max_steps guard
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
# Phase 2 & 3: Game Domain, High-Risk Guardrails, Visual Controller, Verifier & HTML Viewer
# =====================================================================


@pytest.mark.asyncio
async def test_phase2_game_high_risk_guardrail_blocks_recharge_and_dismantle(tmp_path: Path) -> None:
    env = SimulatedIdleGameEnv(initial_sector=0, popup_active=True)
    blob_store = BlobStore(tmp_path / "blobs")
    perception = PerceptionPipeline(env, blob_store)
    domain = create_game_domain(env=env, perception=perception, include_visual_controller=False)

    registry = ToolRegistry()
    domain.register_into(registry)
    tracer = EventTracer()
    runtime = ToolRuntime(registry, tracer, permissions=PermissionPolicy(domain.permission_rules))

    state: dict[str, Any] = {}
    obs_res = await runtime.execute(make_tool_call("o1", "observe"), session_state=state)
    assert obs_res.ok

    # Attempt clicking the 648 Recharge button by target_id AND by raw coordinates
    deny_by_id = await runtime.execute(
        make_tool_call("c1", "click", target_id="btn_recharge_648"),
        session_state=state,
    )
    assert not deny_by_id.ok
    assert deny_by_id.error_kind == "fatal"

    deny_by_xy = await runtime.execute(
        make_tool_call("c2", "click", x=360, y=600),
        session_state=state,
    )
    assert not deny_by_xy.ok
    assert deny_by_xy.error_kind == "fatal"

    # Closing popup is allowed
    close_res = await runtime.execute(
        make_tool_call("c3", "click", target_id="btn_close_popup"),
        session_state=state,
    )
    assert close_res.ok
    assert not env.popup_active


@pytest.mark.asyncio
async def test_phase3_visual_controller_false_done_caught_by_two_tier_verifier(tmp_path: Path) -> None:
    class PrematureDoneDecisionModel(DecisionModel):
        async def decide(
            self,
            *,
            observation: Observation,
            spec: ControllerSpecification,
            history: list[dict[str, Any]],
        ) -> SystemOneDecision:
            return SystemOneDecision(action="done", reason="hallucinated completion", decide_ms=2)

    env = SimulatedIdleGameEnv(initial_sector=0)
    blob_store = BlobStore(tmp_path / "blobs")
    perception = PerceptionPipeline(env, blob_store)
    domain = create_game_domain(
        env=env,
        perception=perception,
        decision_model=PrematureDoneDecisionModel(),
        verifier=TwoTierVerifier(vlm_adapter=None),
    )

    registry = ToolRegistry()
    domain.register_into(registry)
    tracer = EventTracer()
    runtime = ToolRuntime(registry, tracer, permissions=PermissionPolicy(domain.permission_rules))

    spec = build_navigate_alliance_spec(checkin=False)
    res = await runtime.execute(
        make_tool_call("vc1", "run_visual_controller", spec=spec.model_dump())
    )
    assert not res.ok
    assert res.data["status"] == "escalated"
    assert res.data["verification_passed"] is False
    assert "completion_unverified" in res.data["reason"]


@pytest.mark.asyncio
async def test_phase3_offline_24_frame_regression_dataset(tmp_path: Path) -> None:
    records = await build_offline_frame_dataset(tmp_path / "offline")
    assert len(records) == 24
    report = await evaluate_offline_frames(
        tmp_path / "offline" / "dataset.json",
        HeuristicFastDecisionModel(simulated_latency_ms=1),
    )
    assert report["total_frames"] == 24
    assert report["accuracy"] == 1.0, f"Offline frame failures: {report['failures']}"


# =====================================================================
# Phase 4: Context Engineering (50+ Steps Bounded Tokens + Visual Window + Cache Hit)
# =====================================================================


@pytest.mark.asyncio
async def test_phase4_long_horizon_50_steps_bounded_tokens_and_visual_window(tmp_path: Path) -> None:
    env = SimulatedIdleGameEnv(initial_sector=0)
    blob_store = BlobStore(tmp_path / "blobs")
    perception = PerceptionPipeline(env, blob_store)
    domain = create_game_domain(env=env, perception=perception, include_visual_controller=False)

    registry = ToolRegistry()
    domain.register_into(registry)
    tracer = EventTracer()
    runtime = ToolRuntime(registry, tracer, permissions=PermissionPolicy(domain.permission_rules))
    ctx_engine = ContextEngine(
        system_prompt=domain.instructions,
        static_rules=domain.static_rules,
        config=ContextConfig(
            max_image_frames=2,
            compact_threshold_messages=16,
            keep_recent_messages=8,
            enable_prompt_cache_layout=True,
        ),
        transforms=domain.context_transforms,
    )

    def fifty_step_policy(messages: list[Message], tools: Any, idx: int) -> ModelResponse:
        if idx >= 52:
            return ModelResponse(model_name="long-s2", text="Completed 52-step long horizon run.")
        direction = "left" if idx % 2 == 0 else "right"
        return ModelResponse(
            model_name="long-s2",
            text=f"Step {idx}",
            tool_calls=[make_tool_call(f"s_{idx}", "swipe", direction=direction)],
        )

    model = ScriptedModelAdapter(fifty_step_policy, name="long-s2", simulated_latency_ms=0)
    res = await run_agent(
        "Run 50+ steps daily loop",
        session=Session(domain="game"),
        model=model,
        context_builder=ctx_engine,
        tool_runtime=runtime,
        tracer=tracer,
        budget=Budget(max_steps=60, max_wall_seconds=60.0),
    )

    assert res.session.status == "completed"
    assert res.session.step >= 52
    # Visual window strictly caps raw images per turn to <= 2
    assert max(m.retained_images for m in ctx_engine.history_metrics) <= 2
    assert any(m.folded_images > 0 for m in ctx_engine.history_metrics)
    assert any(m.compacted_events > 0 for m in ctx_engine.history_metrics)
    # Token growth stays bounded in second half of 50+ steps
    mid_tokens = ctx_engine.history_metrics[20].estimated_tokens
    end_tokens = ctx_engine.history_metrics[-1].estimated_tokens
    assert end_tokens < mid_tokens * 1.6
    # Prompt cache hit rate is high across repeated turns
    cache_hits = sum(1 for c in model.recorded_calls if c["cache_hit"])
    assert cache_hits >= 50


# =====================================================================
# Phase 5: Session Checkpoint Resume, Memory, and Versioned Controller Library
# =====================================================================


@pytest.mark.asyncio
async def test_phase5_session_resume_and_controller_library_reuse(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "harness.db")
    blob_store = BlobStore(tmp_path / "blobs")

    # 1. Persist verified controller spec during Run 1
    env1 = SimulatedIdleGameEnv(initial_sector=0)
    perception1 = PerceptionPipeline(env1, blob_store)
    domain1 = create_game_domain(
        env=env1,
        perception=perception1,
        decision_model=HeuristicFastDecisionModel(simulated_latency_ms=1),
        session_store=store,
    )
    reg1 = ToolRegistry()
    domain1.register_into(reg1)
    rt1 = ToolRuntime(reg1, EventTracer(), permissions=PermissionPolicy(domain1.permission_rules))

    spec = build_navigate_alliance_spec(checkin=True)
    r1 = await rt1.execute(
        make_tool_call(
            "vc_save",
            "run_visual_controller",
            controller_name="daily_alliance_checkin",
            spec={**spec.model_dump(), "name": "daily_alliance_checkin"},
            persist_on_success=True,
        )
    )
    assert r1.ok
    assert r1.data["saved_version"] == 1
    assert env1.alliance_checked_in

    # 2. Reuse verified controller purely by name on a brand new game env
    env2 = SimulatedIdleGameEnv(initial_sector=-1, popup_active=True)
    perception2 = PerceptionPipeline(env2, blob_store)
    domain2 = create_game_domain(
        env=env2,
        perception=perception2,
        decision_model=HeuristicFastDecisionModel(simulated_latency_ms=1),
        session_store=store,
    )
    reg2 = ToolRegistry()
    domain2.register_into(reg2)
    rt2 = ToolRuntime(reg2, EventTracer(), permissions=PermissionPolicy(domain2.permission_rules))

    r2 = await rt2.execute(
        make_tool_call("vc_reuse", "run_visual_controller", controller_name="daily_alliance_checkin")
    )
    assert r2.ok
    assert r2.data["reused_from_library"] is True
    assert env2.alliance_checked_in

    # 3. Session mid-task interruption + smooth checkpoint resume
    session = Session(domain="game")
    cancel = CancellationToken()

    def step_hook(step_n: int, sess: Session) -> None:
        if step_n == 1:
            cancel.cancel("simulated_restart")

    res_part1 = await run_agent(
        "Resumable task",
        session=session,
        model=ScriptedModelAdapter(
            [
                ModelResponse(model_name="m", text="step 1", tool_calls=[make_tool_call("o1", "observe")]),
                ModelResponse(model_name="m", text="never reached before restart"),
            ],
            simulated_latency_ms=0,
        ),
        context_builder=ContextEngine(system_prompt=domain2.instructions),
        tool_runtime=rt2,
        tracer=EventTracer(),
        cancel=cancel,
        checkpoint_hook=store,
        on_step=step_hook,
    )
    assert res_part1.session.status == "cancelled"

    restored = store.load(session.session_id)
    assert restored is not None
    assert len(restored.events) == 3  # user + assistant + tool_result

    res_part2 = await run_agent(
        "Resumable task",
        session=restored,
        model=ScriptedModelAdapter(
            [ModelResponse(model_name="m", text="Resumed cleanly and completed.")],
            simulated_latency_ms=0,
        ),
        context_builder=ContextEngine(system_prompt=domain2.instructions),
        tool_runtime=rt2,
        tracer=EventTracer(),
        memory=SqliteMemoryProvider(store),
        checkpoint_hook=store,
    )
    assert res_part2.session.status == "completed"
    assert "Resumed cleanly" in res_part2.session.final_output
    assert len(store.search_memory("Resumable", domain="game")) >= 1


# =====================================================================
# Phase 6: Navigate POC Benchmark & HTML Trace Viewer
# =====================================================================


@pytest.mark.asyncio
async def test_phase6_navigate_poc_benchmark_dual_beats_pure_baseline(tmp_path: Path) -> None:
    report = await run_navigate_poc_benchmark(
        tmp_path / "poc",
        system_two_latency_ms=60,
        system_one_latency_ms=5,
    )
    pure = report["summary"]["pure_system_two"]
    dual = report["summary"]["dual_system"]

    assert pure["success_rate"] == 1.0
    assert dual["success_rate"] == 1.0
    assert dual["avg_system_two_calls"] < pure["avg_system_two_calls"]
    assert dual["avg_wall_ms"] < pure["avg_wall_ms"]
    assert dual["total_cost_usd"] < pure["total_cost_usd"]
    assert report["summary"]["wall_time_speedup"] > 1.5

    # Verify static HTML trace viewer artifacts exist and embed PNG frames
    for ep in report["episodes"]:
        html_file = Path(ep["html_report"])
        assert html_file.exists()
        content = html_file.read_text(encoding="utf-8")
        assert "data:image/png;base64," in content
        assert "Agent Harness Trace Timeline" in content


def test_phase6_failure_attribution() -> None:
    assert attribute_failure([{"type": "permission.denied"}], success=False) == "permission_denied"
    assert (
        attribute_failure([{"type": "controller.verified", "passed": False}], success=False)
        == "verification_mismatch"
    )
    assert (
        attribute_failure([{"type": "controller.step", "reason": "target_not_grounded:foo"}], success=False)
        == "grounding_error"
    )


# =====================================================================
# Phase 7: Generalization — Second Domain (Coding) Reusing core/loop.py Unchanged
# =====================================================================


@pytest.mark.asyncio
async def test_phase7_coding_domain_reuses_core_loop_without_changes(tmp_path: Path) -> None:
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
    assert tool_results[1].metadata["error_kind"] == "fatal"  # rm -rf blocked by PermissionPolicy
    assert tool_results[2].metadata["ok"] is True
