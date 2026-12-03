from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from core.subloop import run_subloop
from domains.game.controller.decision_model import DecisionModel
from domains.game.controller.specification import (
    ControllerExecutionConstraints,
    ControllerSpecification,
    ControllerVerificationSpec,
)
from domains.game.controller.verifier import TwoTierVerifier
from domains.game.controller.visual import DynamicVisualController
from domains.game.env.android import GameEnvironment
from domains.game.perception.grounding import PerceptionPipeline
from storage.session_store import SessionStore
from tools.errors import ToolValidationError
from tools.schema import ToolContext, ToolResult, ToolSpec


class RunVisualControllerArgs(BaseModel):
    """Arguments for delegating a closed-loop visual control task to System One."""

    controller_name: str | None = Field(
        default=None,
        description="Optional registered persistent controller name from Controller Library",
    )
    spec: dict[str, Any] | None = Field(
        default=None,
        description="Inline ControllerSpecification dict (or provide objective + target_keywords)",
    )
    objective: str | None = Field(default=None, description="Local visual control objective")
    target_keywords: list[str] = Field(default_factory=list)
    instructions: str = ""
    expected_ocr_keywords: list[str] = Field(default_factory=list)
    expected_screen: str | None = None
    expected_flag: str | None = None
    max_steps: int = Field(default=20, ge=1, le=60)
    timeout_seconds: float = Field(default=45.0, gt=0.0, le=180.0)
    persist_on_success: bool = False


def build_visual_controller_tool(
    *,
    env: GameEnvironment,
    perception: PerceptionPipeline,
    decision_model: DecisionModel,
    verifier: TwoTierVerifier | None = None,
    session_store: SessionStore | None = None,
) -> ToolSpec:
    """
    Exposes DynamicVisualController as a normal Tool in ToolRuntime (Section 05).
    Full inner-loop steps are logged into nested Event Trace spans, while only a compact
    summary + final screenshot_ref returns into System Two's context.
    """

    async def handle_run_visual_controller(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, RunVisualControllerArgs)

        spec: ControllerSpecification | None = None
        reused_from_library = False

        if args.controller_name and session_store is not None and args.spec is None:
            loaded = session_store.load_controller_spec(args.controller_name, verified_only=True)
            if loaded is not None:
                spec = ControllerSpecification.model_validate(loaded["spec"])
                spec.version = loaded["version"]
                reused_from_library = True

        if spec is None:
            if args.spec is not None:
                spec = ControllerSpecification.model_validate(args.spec)
            elif args.objective:
                spec = ControllerSpecification(
                    name=args.controller_name or "ephemeral_visual_controller",
                    objective=args.objective,
                    target_keywords=args.target_keywords,
                    instructions=args.instructions,
                    execution=ControllerExecutionConstraints(
                        max_steps=args.max_steps,
                        timeout_seconds=args.timeout_seconds,
                    ),
                    verification=ControllerVerificationSpec(
                        success=args.objective,
                        expected_ocr_keywords=args.expected_ocr_keywords,
                        expected_screen=args.expected_screen,
                        expected_flag=args.expected_flag,
                    ),
                )
            else:
                raise ToolValidationError(
                    "Provide `controller_name` (registered), `spec`, or `objective`."
                )

        controller = DynamicVisualController(
            spec=spec,
            env=env,
            perception=perception,
            decision_model=decision_model,
            verifier=verifier,
        )

        sub_result = await run_subloop(
            controller,
            tracer=ctx.tracer,
            parent_span_id=ctx.parent_span_id,
            cancel=ctx.cancel,
            max_steps=spec.execution.max_steps,
            timeout_seconds=spec.execution.timeout_seconds,
            parent_budget=ctx.budget,
            attributes={
                "controller_name": spec.name,
                "controller_version": spec.version,
                "objective": spec.objective,
                "reused_from_library": reused_from_library,
            },
        )

        if controller.last_observation is not None:
            ctx.session_state["last_observation"] = controller.last_observation

        # Persist verified controller spec into Controller Library (Phase 5)
        saved_version: int | None = None
        if (
            sub_result.status == "success"
            and args.persist_on_success
            and session_store is not None
        ):
            saved_version = session_store.save_controller_spec(
                name=spec.name,
                spec_dict=spec.model_dump(),
                status="verified",
                metrics={
                    "steps": sub_result.steps,
                    "duration_ms": sub_result.duration_ms,
                    "verification_tier": sub_result.verification_tier,
                },
            )

        ok = sub_result.status == "success"
        summary_lines = [
            f"VisualController '{spec.name}' (v{spec.version}, reused={reused_from_library}) -> {sub_result.status}",
            f"Steps: {sub_result.steps}, Duration: {sub_result.duration_ms}ms, Reason: {sub_result.reason}",
            f"Summary: {sub_result.summary}",
        ]
        if sub_result.verification_tier:
            summary_lines.append(
                f"Verification: tier={sub_result.verification_tier}, passed={sub_result.verification_passed}"
            )
        if saved_version is not None:
            summary_lines.append(f"Persisted to Controller Library as v{saved_version}.")

        return ToolResult(
            ok=ok,
            output="\n".join(summary_lines),
            data={
                "subloop": True,
                "status": sub_result.status,
                "steps": sub_result.steps,
                "duration_ms": sub_result.duration_ms,
                "reason": sub_result.reason,
                "verification_tier": sub_result.verification_tier,
                "verification_passed": sub_result.verification_passed,
                "reused_from_library": reused_from_library,
                "saved_version": saved_version,
            },
            image_refs=[sub_result.final_screenshot_ref] if sub_result.final_screenshot_ref else [],
            error_kind=None if ok else "fatal",
            error_message=None if ok else sub_result.reason,
            escalate=not ok,
        )

    return ToolSpec(
        name="run_visual_controller",
        description=(
            "Delegate a bounded, visually-guided multi-step control task (navigate, search, interact, recover) "
            "to the fast System One Dynamic Visual Controller with two-tier completion verification."
        ),
        args_model=RunVisualControllerArgs,
        handler=handle_run_visual_controller,
        risk_level="guarded",
        timeout_s=185.0,
        tags=["game", "subloop", "visual_controller"],
    )
