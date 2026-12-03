from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from core.budget import Budget, CancellationToken
from core.config import ContextConfig
from core.context import ContextEngine
from core.events import EventTracer
from core.loop import run_agent
from core.session import Session
from domains.game.controller.decision_model import HeuristicFastDecisionModel
from domains.game.controller.specification import build_navigate_alliance_spec
from domains.game.domain import create_game_domain
from domains.game.env.android import SimulatedIdleGameEnv
from domains.game.perception.grounding import PerceptionPipeline
from evals.trace_viewer import render_trace_html
from models.base import Message, ModelResponse
from models.llm.scripted import ScriptedModelAdapter, make_tool_call
from storage.blob_store import BlobStore
from storage.session_store import SessionStore, SqliteMemoryProvider
from storage.trace_store import TraceStore
from tools.permissions import PermissionPolicy
from tools.registry import ToolRegistry
from tools.runtime import ToolRuntime


FailureCategory = Literal[
    "none",
    "grounding_error",
    "decision_error",
    "popup_blocked",
    "verification_mismatch",
    "permission_denied",
    "budget_or_timeout",
]


def attribute_failure(events: list[dict[str, Any]], *, success: bool) -> FailureCategory:
    """Automatic failure attribution (Phase 6): classify root cause from Trace JSONL."""
    if success:
        return "none"
    for ev in events:
        t = ev.get("type", "")
        reason = str(ev.get("reason", "") or ev.get("error", "")).lower()
        if t == "permission.denied" or "permission denied" in reason:
            return "permission_denied"
        if t == "controller.verified" and ev.get("passed") is False:
            return "verification_mismatch"
        if "target_not_grounded" in reason or "not found in current observation" in reason:
            return "grounding_error"
        if "popup" in reason:
            return "popup_blocked"
        if "budget" in reason or "timeout" in reason or "max_steps" in reason:
            return "budget_or_timeout"
    return "decision_error"


def _pure_system_two_policy(
    messages: list[Message],
    tools: list[dict[str, Any]] | None,
    step_idx: int,
    *,
    checkin: bool = True,
) -> ModelResponse:
    """Simulates a pure System Two model driving atomic click/swipe/observe step-by-step."""
    last_tool_text = ""
    for m in reversed(messages):
        if m.role == "tool":
            last_tool_text = m.text
            break

    if step_idx == 0 or not last_tool_text:
        return ModelResponse(
            model_name="pure-system-two",
            text="Observing initial game screen.",
            tool_calls=[make_tool_call(f"tc_{step_idx}", "observe", reason="initial screen")],
        )

    # Inspect only the candidate listing portion of the latest observation (ignore Executed prefix)
    candidates_section = (
        last_tool_text.split("Interactive candidates:", 1)[1]
        if "Interactive candidates:" in last_tool_text
        else last_tool_text
    )

    if "[FATAL ERROR]" in last_tool_text or "[VALIDATION ERROR]" in last_tool_text:
        return ModelResponse(
            model_name="pure-system-two",
            text="Recovering by observing current screen.",
            tool_calls=[make_tool_call(f"tc_{step_idx}", "observe", reason="recover")],
        )

    if "btn_close_popup" in candidates_section:
        return ModelResponse(
            model_name="pure-system-two",
            text="Closing promotional popup.",
            tool_calls=[make_tool_call(f"tc_{step_idx}", "click", target_id="btn_close_popup")],
        )

    if checkin and "[已完成]" in candidates_section and "alliance_panel" in last_tool_text:
        return ModelResponse(
            model_name="pure-system-two",
            text="Daily alliance check-in confirmed complete.",
        )

    if not checkin and "alliance_panel" in last_tool_text:
        return ModelResponse(
            model_name="pure-system-two",
            text="Reached Alliance Panel.",
        )

    if "btn_alliance_checkin" in candidates_section:
        return ModelResponse(
            model_name="pure-system-two",
            text="Clicking daily alliance check-in.",
            tool_calls=[make_tool_call(f"tc_{step_idx}", "click", target_id="btn_alliance_checkin")],
        )

    if "bldg_alliance" in candidates_section:
        return ModelResponse(
            model_name="pure-system-two",
            text="Alliance Hall visible; clicking to enter.",
            tool_calls=[make_tool_call(f"tc_{step_idx}", "click", target_id="bldg_alliance")],
        )

    return ModelResponse(
        model_name="pure-system-two",
        text="Swiping left to search eastward for Alliance Hall.",
        tool_calls=[make_tool_call(f"tc_{step_idx}", "swipe", direction="left")],
    )


def _dual_system_policy(
    messages: list[Message],
    tools: list[dict[str, Any]] | None,
    step_idx: int,
    *,
    checkin: bool = True,
) -> ModelResponse:
    """Simulates System Two delegating navigation + check-in to System One in a single tool call."""
    if step_idx == 0:
        spec = build_navigate_alliance_spec(checkin=checkin)
        return ModelResponse(
            model_name="dual-system-two",
            text="Delegating Alliance navigation & check-in to Dynamic Visual Controller.",
            tool_calls=[
                make_tool_call(
                    "tc_delegate_0",
                    "run_visual_controller",
                    controller_name=spec.name,
                    spec=spec.model_dump(),
                    persist_on_success=True,
                )
            ],
        )
    return ModelResponse(
        model_name="dual-system-two",
        text="Visual Controller verified daily alliance task completion.",
    )


@dataclass
class EpisodeEvalMetrics:
    mode: str
    scenario: str
    success: bool
    failure_category: FailureCategory
    wall_ms: int
    system_two_calls: int
    system_one_steps: int
    total_actions: int
    cost_usd: float
    cache_hit_ratio: float
    max_images_in_context: int
    trace_path: str
    html_report: str


async def run_navigate_poc_benchmark(
    output_dir: Path,
    *,
    system_two_latency_ms: int = 120,
    system_one_latency_ms: int = 15,
) -> dict[str, Any]:
    """
    Executes the Navigate POC A/B Comparison (Section 08 Phase 3 & Phase 6):
    Compares Mode A (Pure System Two baseline) vs Mode C (Dual-System Dynamic Visual Controller)
    across identical initial states (including unexpected promotional popup recovery).
    """
    output_dir = Path(output_dir)
    blobs_dir = output_dir / "blobs"
    traces_dir = output_dir / "traces"
    reports_dir = output_dir / "reports"
    store = SessionStore(output_dir / "eval.db")
    blob_store = BlobStore(blobs_dir)
    trace_store = TraceStore(traces_dir)

    scenarios = [
        {"name": "sector_0_clean", "initial_sector": 0, "popup_active": False},
        {"name": "sector_m1_with_popup", "initial_sector": -1, "popup_active": True},
        {"name": "sector_m2_long_nav", "initial_sector": -2, "popup_active": False},
    ]

    episodes: list[EpisodeEvalMetrics] = []

    for mode in ("pure_system_two", "dual_system"):
        for sc in scenarios:
            env = SimulatedIdleGameEnv(
                initial_sector=sc["initial_sector"],
                popup_active=sc["popup_active"],
            )
            perception = PerceptionPipeline(env, blob_store)
            decision_model = HeuristicFastDecisionModel(simulated_latency_ms=system_one_latency_ms)
            domain = create_game_domain(
                env=env,
                perception=perception,
                decision_model=decision_model,
                session_store=store,
                include_visual_controller=(mode == "dual_system"),
            )

            registry = ToolRegistry()
            domain.register_into(registry)
            permissions = PermissionPolicy(rules=domain.permission_rules)

            trace_id = f"eval_{mode}_{sc['name']}"
            trace_path = trace_store.path_for(trace_id)
            if trace_path.exists():
                trace_path.unlink()
            tracer = EventTracer(trace_id=trace_id, sinks=[trace_store.create_sink(trace_id)])
            runtime = ToolRuntime(registry, tracer, permissions=permissions)
            context_engine = ContextEngine(
                system_prompt=domain.instructions,
                static_rules=domain.static_rules,
                config=ContextConfig(max_image_frames=3),
                transforms=domain.context_transforms,
            )

            if mode == "pure_system_two":
                model = ScriptedModelAdapter(
                    lambda msgs, tools, idx: _pure_system_two_policy(msgs, tools, idx, checkin=True),
                    name="pure-system-two",
                    simulated_latency_ms=system_two_latency_ms,
                )
            else:
                model = ScriptedModelAdapter(
                    lambda msgs, tools, idx: _dual_system_policy(msgs, tools, idx, checkin=True),
                    name="dual-system-two",
                    simulated_latency_ms=system_two_latency_ms,
                )

            session = Session(domain="game")
            t0 = time.monotonic()
            result = await run_agent(
                "完成每日联盟签到",
                session=session,
                model=model,
                context_builder=context_engine,
                tool_runtime=runtime,
                tracer=tracer,
                budget=Budget(max_steps=20, max_wall_seconds=60.0),
                cancel=CancellationToken(),
                memory=SqliteMemoryProvider(store),
                checkpoint_hook=store,
            )
            wall_ms = max(1, int((time.monotonic() - t0) * 1000))
            events = TraceStore.load_jsonl(trace_path)
            success = bool(env.alliance_checked_in and result.session.status == "completed")
            failure_cat = attribute_failure(events, success=success)
            s1_steps = sum(1 for e in events if e.get("type") == "controller.step")
            max_imgs = max((m.retained_images for m in context_engine.history_metrics), default=0)

            html_path = render_trace_html(
                trace_path,
                reports_dir / f"{trace_id}.html",
                blobs_dir=blobs_dir,
            )

            episodes.append(
                EpisodeEvalMetrics(
                    mode=mode,
                    scenario=sc["name"],
                    success=success,
                    failure_category=failure_cat,
                    wall_ms=wall_ms,
                    system_two_calls=model.call_count,
                    system_one_steps=s1_steps,
                    total_actions=env.action_count,
                    cost_usd=float(result.budget_summary["cost_usd"]),
                    cache_hit_ratio=float(result.budget_summary["cache_hit_ratio"]),
                    max_images_in_context=max_imgs,
                    trace_path=str(trace_path),
                    html_report=str(html_path),
                )
            )

    def summarize(mode_name: str) -> dict[str, Any]:
        subset = [e for e in episodes if e.mode == mode_name]
        n = len(subset) or 1
        return {
            "episodes": len(subset),
            "success_rate": round(sum(1 for e in subset if e.success) / n, 4),
            "avg_wall_ms": round(sum(e.wall_ms for e in subset) / n, 1),
            "avg_system_two_calls": round(sum(e.system_two_calls for e in subset) / n, 2),
            "avg_system_one_steps": round(sum(e.system_one_steps for e in subset) / n, 2),
            "total_cost_usd": round(sum(e.cost_usd for e in subset), 6),
            "avg_cache_hit_ratio": round(sum(e.cache_hit_ratio for e in subset) / n, 4),
            "max_images_in_context": max((e.max_images_in_context for e in subset), default=0),
        }

    pure_sum = summarize("pure_system_two")
    dual_sum = summarize("dual_system")
    speedup = (
        round(pure_sum["avg_wall_ms"] / dual_sum["avg_wall_ms"], 2)
        if dual_sum["avg_wall_ms"] > 0
        else 1.0
    )
    cost_saving_pct = (
        round((1.0 - dual_sum["total_cost_usd"] / pure_sum["total_cost_usd"]) * 100.0, 1)
        if pure_sum["total_cost_usd"] > 0
        else 0.0
    )

    report = {
        "summary": {
            "pure_system_two": pure_sum,
            "dual_system": dual_sum,
            "wall_time_speedup": speedup,
            "cost_reduction_pct": cost_saving_pct,
        },
        "episodes": [e.__dict__ for e in episodes],
    }
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report
