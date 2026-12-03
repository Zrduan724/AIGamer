from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from core.subloop import run_subloop
from domains.game.controller.gui_controller import GuiController, GuiGoal
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.nav_controller import NavigationController, NavigationGoal
from domains.game.env.scrcpy_driver import ScrcpyClient
from tools.schema import ToolContext, ToolResult, ToolSpec


class RunGuiControllerArgs(BaseModel):
    """System Two -> System One discrete touch GUI control request."""

    objective: str = Field(description="What discrete UI goal to achieve (e.g., open panel, tap button, dismiss popup)")
    target_description: str = Field(description="Visual description of the UI element to locate and tap")
    completion_criteria: str = Field(description="Clear visual condition proving the UI step is finished")
    hint: str = Field(default="", description="Optional UI navigation hint")
    allowed_actions: list[str] = Field(
        default_factory=lambda: [
            "click_target",
            "dismiss_popup",
            "scroll_down",
            "scroll_up",
            "wait",
            "done",
            "escalate",
        ]
    )
    scroll_region_norm: tuple[float, float, float, float] = (0.12, 0.25, 0.55, 0.72)
    max_steps: int = Field(default=8, ge=1, le=30)
    timeout_seconds: float = Field(default=25.0, gt=0.0, le=120.0)
    complete_after_single_tap: bool = False


class RunNavigationControllerArgs(BaseModel):
    """System Two -> System One continuous virtual-joystick navigation request."""

    goal: str = Field(description="Navigation objective (e.g., walk to coin stack / NPC / doorway)")
    target_description: str = Field(description="Visual description of the target object or NPC")
    offscreen_hint: str = Field(default="", description="Coarse corridor/direction hint when target is off-screen")
    max_steps: int = Field(default=12, ge=1, le=40)
    timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    arrival_distance_norm: float = Field(default=0.08, gt=0.01, lt=0.4)
    reached_prob_threshold: float = Field(default=0.80, gt=0.3, lt=1.0)


def build_gui_controller_tool(
    *,
    scrcpy_client: ScrcpyClient,
    jev_client: JevDecisionClient,
) -> ToolSpec:
    """Expose GuiController as a standard SubLoop Tool in ToolRuntime."""

    async def handle_gui_controller(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, RunGuiControllerArgs)
        goal = GuiGoal(
            objective=args.objective,
            target_description=args.target_description,
            completion_criteria=args.completion_criteria,
            hint=args.hint,
            allowed_actions=list(args.allowed_actions),
            scroll_region_norm=args.scroll_region_norm,
            complete_after_single_tap=args.complete_after_single_tap,
        )
        ctrl = GuiController(
            scrcpy_client=scrcpy_client,
            jev_client=jev_client,
            gui_goal=goal,
        )
        sub_res = await run_subloop(
            ctrl,
            tracer=ctx.tracer,
            parent_span_id=ctx.parent_span_id,
            cancel=ctx.cancel,
            max_steps=args.max_steps,
            timeout_seconds=args.timeout_seconds,
            parent_budget=ctx.budget,
            attributes={"controller": "gui_controller", "objective": args.objective},
        )
        ok = sub_res.status == "success"
        return ToolResult(
            ok=ok,
            output=f"GuiController -> {sub_res.status} in {sub_res.steps} steps ({sub_res.duration_ms}ms): {sub_res.reason}",
            data={
                "subloop": True,
                "controller": "gui_controller",
                "status": sub_res.status,
                "steps": sub_res.steps,
                "duration_ms": sub_res.duration_ms,
                "reason": sub_res.reason,
                "telemetry": [t.__dict__ for t in ctrl.telemetry],
            },
            error_kind=None if ok else "fatal",
            error_message=None if ok else sub_res.reason,
            escalate=not ok,
        )

    return ToolSpec(
        name="run_gui_controller",
        description=(
            "Execute bounded discrete mobile UI actions (tap buttons, scroll lists, close popups, "
            "switch scenes) via Jev System One visual grounding."
        ),
        args_model=RunGuiControllerArgs,
        handler=handle_gui_controller,
        risk_level="guarded",
        timeout_s=125.0,
        tags=["game", "subloop", "gui_controller"],
    )


def build_navigation_controller_tool(
    *,
    scrcpy_client: ScrcpyClient,
    jev_client: JevDecisionClient,
) -> ToolSpec:
    """Expose continuous-joystick NavigationController as a standard SubLoop Tool in ToolRuntime."""

    async def handle_nav_controller(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, RunNavigationControllerArgs)
        nav_goal = NavigationGoal(
            goal=args.goal,
            target_description=args.target_description,
            offscreen_hint=args.offscreen_hint,
            arrival_distance_norm=args.arrival_distance_norm,
            reached_prob_threshold=args.reached_prob_threshold,
        )
        ctrl = NavigationController(
            scrcpy_client=scrcpy_client,
            jev_client=jev_client,
            nav_goal=nav_goal,
        )
        ctrl.start_background_guard()
        try:
            sub_res = await run_subloop(
                ctrl,
                tracer=ctx.tracer,
                parent_span_id=ctx.parent_span_id,
                cancel=ctx.cancel,
                max_steps=args.max_steps,
                timeout_seconds=args.timeout_seconds,
                parent_budget=ctx.budget,
                attributes={"controller": "navigation_controller", "goal": args.goal},
            )
        finally:
            await ctrl.stop_background_guard()

        ok = sub_res.status == "success"
        return ToolResult(
            ok=ok,
            output=f"NavigationController -> {sub_res.status} in {sub_res.steps} steps ({sub_res.duration_ms}ms): {sub_res.reason}",
            data={
                "subloop": True,
                "controller": "navigation_controller",
                "status": sub_res.status,
                "steps": sub_res.steps,
                "duration_ms": sub_res.duration_ms,
                "reason": sub_res.reason,
                "telemetry": [t.__dict__ for t in ctrl.telemetry],
            },
            error_kind=None if ok else "fatal",
            error_message=None if ok else sub_res.reason,
            escalate=not ok,
        )

    return ToolSpec(
        name="run_navigation_controller",
        description=(
            "Execute continuous virtual-joystick character movement and obstacle avoidance "
            "with instant modal-popup brake via Jev System One + 25 Hz scrcpy JoystickDriver."
        ),
        args_model=RunNavigationControllerArgs,
        handler=handle_nav_controller,
        risk_level="guarded",
        timeout_s=125.0,
        tags=["game", "subloop", "navigation_controller"],
    )
