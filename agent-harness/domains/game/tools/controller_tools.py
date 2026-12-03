from __future__ import annotations

import asyncio
import time
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from core.subloop import run_subloop
from domains.game.controller.gui_controller import GuiController, GuiGoal, encode_frame_jpeg
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.nav_controller import NavigationController, NavigationGoal
from domains.game.controller.waypoint_controller import WaypointGoal, WaypointWalkController
from domains.game.env.scrcpy_driver import ScrcpyClient
from domains.game.memory.sash_memory import PlanStep, SashMemoryManager
from domains.game.perception.motion import MotionStateEstimator, render_coordinate_grid_overlay
from domains.game.profile import GameProfile, load_game_profile
from storage.blob_store import BlobStore
from tools.schema import ToolContext, ToolResult, ToolSpec


def _build_motion_estimator(profile: GameProfile, *, min_displacement_px: float = 2.0, stuck_threshold: int = 3) -> MotionStateEstimator:
    """Create a MotionStateEstimator parameterized exclusively by GameProfile."""
    return MotionStateEstimator(
        min_displacement_px=min_displacement_px,
        dark_overlay_ratio=profile.perception.dark_overlay_ratio,
        dark_overlay_max_luma=profile.perception.dark_overlay_max_luma,
        stuck_threshold=stuck_threshold,
        banner_config=profile.perception.popup_banner.model_dump(),
    )


def _capture_snapshot_to_blob(
    scrcpy_client: ScrcpyClient,
    blob_store: BlobStore | None,
    *,
    resize_width: int = 480,
    jpeg_quality: int = 80,
    draw_grid: bool = True,
    avatar_center_norm: tuple[float, float] = (0.50, 0.50),
) -> tuple[str | None, bytes | None]:
    """
    Capture latest scrcpy frame, returning:
      - blob ref (with subtle [0.1..0.9] coordinate grid when `draw_grid=True` so System Two
        can read exact waypoint coordinates for `walk_to_point`),
      - raw clean JPEG bytes (for scene probes & frame-change hashing).
    """
    frame = scrcpy_client.get_latest_frame(copy=True)
    if frame is None:
        return None, None
    raw_jpg = encode_frame_jpeg(frame.bgr, resize_width=resize_width, jpeg_quality=jpeg_quality)
    if blob_store is None:
        return None, raw_jpg
    display_jpg = (
        render_coordinate_grid_overlay(
            frame.bgr,
            resize_width=resize_width,
            jpeg_quality=jpeg_quality,
            avatar_center_norm=avatar_center_norm,
        )
        if draw_grid
        else raw_jpg
    )
    ref = blob_store.put_bytes(display_jpg, ext="jpg")
    return ref, raw_jpg


class ObserveScreenArgs(BaseModel):
    reason: str = Field(default="inspect current game screen and scene state")
    probe_scene: bool = Field(default=True, description="Run fast Jev multi-Noul scene classifier")


class UpdatePlanArgs(BaseModel):
    steps: list[PlanStep] = Field(description="Ordered high-level checklist for the current task")
    current_scene: str | None = Field(default=None, description="Optional updated scene name")
    note: str = Field(default="", description="Optional short reflection or progress note")


class AtomicTapArgs(BaseModel):
    x_norm: float = Field(ge=0.0, le=1.0, description="Normalized X coordinate (0.0=left, 1.0=right)")
    y_norm: float = Field(ge=0.0, le=1.0, description="Normalized Y coordinate (0.0=top, 1.0=bottom)")
    reason: str = Field(default="fallback direct tap")


class AtomicSwipeArgs(BaseModel):
    x1_norm: float = Field(ge=0.0, le=1.0)
    y1_norm: float = Field(ge=0.0, le=1.0)
    x2_norm: float = Field(ge=0.0, le=1.0)
    y2_norm: float = Field(ge=0.0, le=1.0)
    duration_ms: int = Field(default=320, ge=80, le=2000)
    reason: str = Field(default="fallback direct swipe")


class AtomicWaitArgs(BaseModel):
    seconds: float = Field(default=1.5, ge=0.2, le=15.0)
    reason: str = Field(default="wait for transition or loading")


VALID_GUI_ACTIONS = {
    "click_target",
    "dismiss_popup",
    "scroll_down",
    "scroll_up",
    "wait",
    "done",
    "escalate",
}

GUI_ACTION_ALIASES = {
    "tap": "click_target",
    "click": "click_target",
    "press": "click_target",
    "close_popup": "dismiss_popup",
    "dismiss": "dismiss_popup",
    "swipe_up": "scroll_down",
    "swipe_down": "scroll_up",
}


class RunGuiControllerArgs(BaseModel):
    """System Two -> System One discrete touch GUI control request."""

    objective: str = Field(description="What discrete UI goal to achieve (e.g., open panel, tap button, dismiss popup)")
    target_description: str = Field(description="Visual description of the UI element to locate and tap")
    completion_criteria: str = Field(description="Clear visual condition proving the UI step is finished")
    hint: str = Field(default="", description="Optional UI navigation hint")
    allowed_actions: list[
        Literal["click_target", "dismiss_popup", "scroll_down", "scroll_up", "wait", "done", "escalate"]
    ] = Field(
        default_factory=lambda: [
            "click_target",
            "dismiss_popup",
            "scroll_down",
            "scroll_up",
            "wait",
            "done",
            "escalate",
        ],
        description=(
            "Allowed discrete GUI actions. Valid values ONLY: "
            "click_target, dismiss_popup, scroll_down, scroll_up, wait, done, escalate."
        ),
    )
    scroll_region_norm: tuple[float, float, float, float] = (0.12, 0.25, 0.55, 0.72)
    max_steps: int = Field(default=12, ge=1, le=30)
    timeout_seconds: float = Field(default=35.0, gt=0.0, le=120.0)
    complete_after_single_tap: bool = False

    @field_validator("allowed_actions", mode="before")
    @classmethod
    def _normalize_allowed_actions(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value
        normalized: list[str] = []
        for item in value:
            raw = str(item).strip().lower()
            mapped = GUI_ACTION_ALIASES.get(raw, raw)
            if mapped in VALID_GUI_ACTIONS and mapped not in normalized:
                normalized.append(mapped)
        # Always preserve at least click_target + done + escalate if list became degenerate
        if not normalized or normalized == ["wait"]:
            for fallback in ("click_target", "dismiss_popup", "done", "escalate"):
                if fallback not in normalized:
                    normalized.append(fallback)
        return normalized


class RunNavigationControllerArgs(BaseModel):
    """System Two -> System One continuous virtual-joystick navigation request."""

    mode: Literal["walk_to_point", "approach_target"] = Field(
        default="walk_to_point",
        description=(
            "Navigation mode: "
            "'walk_to_point' (PREFERRED for visible unobstructed doorways, corridors, floor coin stacks, and boards): "
            "walks directly to exact screen coordinates (target_x_norm, target_y_norm) using fast optical-flow odometry "
            "with zero LLM latency and crisp stopping; "
            "'approach_target': semantic Jev-guided tracking for moving NPCs or off-screen search."
        ),
    )
    goal: str = Field(description="Navigation objective (e.g., walk through doorway to (0.35, 0.68) / walk to coin pile)")
    target_x_norm: float | None = Field(
        default=None,
        ge=0.05,
        le=0.95,
        description="Required for mode='walk_to_point': normalized X coordinate (0.0=left, 1.0=right) read from the cyan grid.",
    )
    target_y_norm: float | None = Field(
        default=None,
        ge=0.08,
        le=0.92,
        description="Required for mode='walk_to_point': normalized Y coordinate (0.0=top, 1.0=bottom) read from the cyan grid.",
    )
    avatar_x_norm: float = Field(
        default=0.50,
        ge=0.1,
        le=0.9,
        description="Optional current player character X position on screen (default 0.50 center; adjust if camera hit a room edge).",
    )
    avatar_y_norm: float = Field(
        default=0.50,
        ge=0.1,
        le=0.9,
        description="Optional current player character Y position on screen (default 0.50 center; adjust if camera hit a room edge).",
    )
    target_description: str = Field(
        default="",
        description="Visual description of the target object or NPC (required for mode='approach_target')",
    )
    offscreen_hint: str = Field(default="", description="Coarse corridor/direction hint when target is off-screen")
    max_steps: int = Field(default=20, ge=1, le=40)
    timeout_seconds: float = Field(default=25.0, gt=0.0, le=120.0)
    arrival_distance_norm: float = Field(default=0.08, gt=0.01, lt=0.4)
    reached_prob_threshold: float = Field(default=0.80, gt=0.3, lt=1.0)


def build_observe_screen_tool(
    *,
    scrcpy_client: ScrcpyClient,
    jev_client: JevDecisionClient,
    blob_store: BlobStore,
    sash_manager: SashMemoryManager | None = None,
    profile: GameProfile | None = None,
) -> ToolSpec:
    active_profile = profile or load_game_profile()
    probe_questions = active_profile.scene_probe_questions()

    async def handle_observe(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, ObserveScreenArgs)
        ref, jpg = _capture_snapshot_to_blob(
            scrcpy_client,
            blob_store,
            avatar_center_norm=active_profile.joystick.avatar_center_norm,
        )
        if ref is None or jpg is None:
            return ToolResult(ok=False, output="No scrcpy frame available.", error_kind="transient", error_message="no_frame")

        scene = "unknown"
        probs: dict[str, float] = {}
        probe_ms = 0
        if args.probe_scene and probe_questions:
            probs, probe_ms = await jev_client.check_state(
                image_bytes=jpg, questions=probe_questions, image_format="jpg"
            )
            scene = active_profile.classify_scene(probs)

        if sash_manager is not None:
            ws = sash_manager.get_state(ctx.session_state)
            prev_scene = ws.current_scene
            ws.current_scene = scene if scene != "unknown" else prev_scene
            if not ws.milestones:
                sash_manager.promote_milestone(
                    ctx.session_state,
                    stage="initial_observe",
                    scene=ws.current_scene,
                    trigger="initial",
                    summary=f"Initial screen observed (scene={ws.current_scene})",
                    screenshot_ref=ref,
                    current_event_count=int(ctx.session_state.get("event_count", 0)),
                    sawtooth_reset=False,
                )
            elif scene != "unknown" and scene != prev_scene:
                sash_manager.promote_milestone(
                    ctx.session_state,
                    stage="scene_transition",
                    scene=scene,
                    trigger="scene_change",
                    summary=f"Scene transitioned {prev_scene} -> {scene}",
                    screenshot_ref=ref,
                    current_event_count=int(ctx.session_state.get("event_count", 0)),
                    sawtooth_reset=True,
                )

        prob_str = ", ".join(f"{k}={v:.2f}" for k, v in probs.items())
        return ToolResult(
            ok=True,
            output=f"Observed live frame ({scrcpy_client.screen_width}x{scrcpy_client.screen_height}). Scene={scene} ({prob_str}, probe={probe_ms}ms).",
            data={"scene": scene, "probs": probs, "probe_ms": probe_ms},
            image_refs=[ref],
        )

    return ToolSpec(
        name="observe_screen",
        description=f"Capture the latest live game screenshot and classify the active scene ({active_profile.scene_names_summary()}).",
        args_model=ObserveScreenArgs,
        handler=handle_observe,
        risk_level="safe",
        timeout_s=15.0,
        tags=["game", "observe"],
    )


def build_update_plan_tool(*, sash_manager: SashMemoryManager) -> ToolSpec:
    async def handle_update_plan(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, UpdatePlanArgs)
        ws = sash_manager.update_plan(
            ctx.session_state,
            steps=[s.model_dump() for s in args.steps],
            current_scene=args.current_scene,
            note=args.note,
        )
        return ToolResult(
            ok=True,
            output="Updated working plan:\n" + ws.render_compact_text(),
            data={"plan_len": len(ws.plan), "current_scene": ws.current_scene},
        )

    return ToolSpec(
        name="update_plan",
        description=(
            "Create or update the explicit multi-step checklist in Working Memory so progress survives "
            "interruptions, popups, and long trajectories."
        ),
        args_model=UpdatePlanArgs,
        handler=handle_update_plan,
        risk_level="safe",
        timeout_s=5.0,
        tags=["game", "memory", "plan"],
    )


def build_gui_controller_tool(
    *,
    scrcpy_client: ScrcpyClient,
    jev_client: JevDecisionClient,
    blob_store: BlobStore | None = None,
    sash_manager: SashMemoryManager | None = None,
    profile: GameProfile | None = None,
) -> ToolSpec:
    """Expose GuiController as a standard SubLoop Tool in ToolRuntime (returns fresh terminal frame)."""
    active_profile = profile or load_game_profile()
    probe_questions = active_profile.scene_probe_questions()

    async def handle_gui_controller(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, RunGuiControllerArgs)
        scroll_region = (
            args.scroll_region_norm
            if args.scroll_region_norm != (0.12, 0.25, 0.55, 0.72)
            else active_profile.joystick.scroll_region_norm
        )
        goal = GuiGoal(
            objective=args.objective,
            target_description=args.target_description,
            completion_criteria=args.completion_criteria,
            hint=args.hint,
            allowed_actions=list(args.allowed_actions),
            scroll_region_norm=scroll_region,
            popup_examples_hint=active_profile.perception.popup_examples_hint,
            popup_close_hint=active_profile.perception.popup_close_hint,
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

        # Capture fresh terminal screenshot + update SASH Meeting Rail
        ref, jpg = _capture_snapshot_to_blob(
            scrcpy_client,
            blob_store,
            avatar_center_norm=active_profile.joystick.avatar_center_norm,
        )
        scene = "unknown"
        if jpg is not None and blob_store is not None and probe_questions:
            try:
                probs, _ = await jev_client.check_state(
                    image_bytes=jpg, questions=probe_questions, image_format="jpg"
                )
                scene = active_profile.classify_scene(probs)
            except Exception:
                pass

        warning = ""
        if sash_manager is not None:
            sig = f"gui:{args.objective[:48]}"
            warning = sash_manager.record_turn_feedback(
                ctx.session_state, action_signature=sig, frame_bytes=jpg
            )
            ws = sash_manager.get_state(ctx.session_state)
            prev_scene = ws.current_scene
            eff_scene = scene if scene != "unknown" else prev_scene
            ws.current_scene = eff_scene
            if ref is not None and (ok or eff_scene != prev_scene or sub_res.status == "escalated"):
                trigger: Literal["scene_change", "stage_done", "escalation"] = (
                    "scene_change"
                    if eff_scene != prev_scene
                    else ("stage_done" if ok else "escalation")
                )
                sash_manager.promote_milestone(
                    ctx.session_state,
                    stage=f"gui:{args.objective[:36]}",
                    scene=eff_scene,
                    trigger=trigger,
                    summary=f"GuiController {sub_res.status} ({sub_res.steps} steps): {sub_res.reason}",
                    screenshot_ref=ref,
                    current_event_count=int(ctx.session_state.get("event_count", 0)),
                    sawtooth_reset=ok,
                )

        lines = [
            f"GuiController -> {sub_res.status} in {sub_res.steps} steps ({sub_res.duration_ms}ms): {sub_res.reason}",
            f"Post-action scene: {scene}",
        ]
        if warning:
            lines.append(f"[GUARDRAIL] {warning}")

        return ToolResult(
            ok=ok,
            output="\n".join(lines),
            data={
                "subloop": True,
                "controller": "gui_controller",
                "status": sub_res.status,
                "steps": sub_res.steps,
                "duration_ms": sub_res.duration_ms,
                "reason": sub_res.reason,
                "scene": scene,
                "telemetry": [t.__dict__ for t in ctrl.telemetry],
            },
            image_refs=[ref] if ref else [],
            error_kind=None if ok else "fatal",
            error_message=None if ok else sub_res.reason,
            escalate=not ok,
        )

    return ToolSpec(
        name="run_gui_controller",
        description=(
            "Execute bounded discrete mobile UI actions (tap buttons, scroll lists, close popups, "
            "switch scenes) via Jev System One visual grounding. Returns a fresh post-action screenshot."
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
    blob_store: BlobStore | None = None,
    sash_manager: SashMemoryManager | None = None,
    profile: GameProfile | None = None,
) -> ToolSpec:
    """Expose continuous-joystick NavigationController / WaypointWalkController as a standard SubLoop Tool."""
    active_profile = profile or load_game_profile()
    probe_questions = active_profile.scene_probe_questions()

    async def handle_nav_controller(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, RunNavigationControllerArgs)

        use_waypoint = (
            args.mode == "walk_to_point"
            and args.target_x_norm is not None
            and args.target_y_norm is not None
        )

        if use_waypoint:
            assert args.target_x_norm is not None and args.target_y_norm is not None
            wp = WaypointGoal(
                target_x_norm=args.target_x_norm,
                target_y_norm=args.target_y_norm,
                reason=args.goal,
                avatar_x_norm=args.avatar_x_norm,
                avatar_y_norm=args.avatar_y_norm,
                anchor_norm=active_profile.joystick.anchor_norm,
                radius_norm=active_profile.joystick.radius_norm,
            )
            wp_ctrl = WaypointWalkController(
                scrcpy_client=scrcpy_client,
                waypoint=wp,
                motion_estimator=_build_motion_estimator(
                    active_profile,
                    min_displacement_px=1.6,
                    stuck_threshold=wp.stuck_ticks_limit,
                ),
            )
            wp_ctrl.start_motion()
            try:
                sub_res = await run_subloop(
                    wp_ctrl,
                    tracer=ctx.tracer,
                    parent_span_id=ctx.parent_span_id,
                    cancel=ctx.cancel,
                    max_steps=95,
                    timeout_seconds=min(args.timeout_seconds, 10.0),
                    parent_budget=ctx.budget,
                    attributes={
                        "controller": "waypoint_walk_controller",
                        "goal": args.goal,
                        "target": [round(args.target_x_norm, 3), round(args.target_y_norm, 3)],
                    },
                )
            finally:
                wp_ctrl.stop_motion()
            controller_label = "WaypointWalkController"
            telemetry_rows: list[dict[str, Any]] = wp_ctrl.telemetry[-12:]
        else:
            nav_goal = NavigationGoal(
                goal=args.goal,
                target_description=args.target_description or args.goal,
                offscreen_hint=args.offscreen_hint,
                anchor_norm=active_profile.joystick.anchor_norm,
                radius_norm=active_profile.joystick.radius_norm,
                arrival_distance_norm=args.arrival_distance_norm,
                reached_prob_threshold=args.reached_prob_threshold,
                popup_examples_hint=active_profile.perception.popup_examples_hint,
            )
            ctrl = NavigationController(
                scrcpy_client=scrcpy_client,
                jev_client=jev_client,
                nav_goal=nav_goal,
                motion_estimator=_build_motion_estimator(
                    active_profile,
                    min_displacement_px=2.0,
                    stuck_threshold=2,
                ),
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
            controller_label = "NavigationController"
            telemetry_rows = [t.__dict__ for t in ctrl.telemetry]

        ok = sub_res.status == "success"
        ref, jpg = _capture_snapshot_to_blob(
            scrcpy_client,
            blob_store,
            avatar_center_norm=active_profile.joystick.avatar_center_norm,
        )
        scene = "unknown"
        if jpg is not None and blob_store is not None and probe_questions:
            try:
                probs, _ = await jev_client.check_state(
                    image_bytes=jpg, questions=probe_questions, image_format="jpg"
                )
                scene = active_profile.classify_scene(probs)
            except Exception:
                pass

        warning = ""
        if sash_manager is not None:
            sig = (
                f"wp:{args.target_x_norm:.2f},{args.target_y_norm:.2f}"
                if use_waypoint and args.target_x_norm is not None and args.target_y_norm is not None
                else f"nav:{args.goal[:48]}"
            )
            warning = sash_manager.record_turn_feedback(
                ctx.session_state, action_signature=sig, frame_bytes=jpg
            )
            ws = sash_manager.get_state(ctx.session_state)
            eff_scene = scene if scene != "unknown" else ws.current_scene
            ws.current_scene = eff_scene
            if ref is not None:
                trigger: Literal["stage_done", "escalation"] = "stage_done" if ok else "escalation"
                sash_manager.promote_milestone(
                    ctx.session_state,
                    stage=f"nav:{args.goal[:36]}",
                    scene=eff_scene,
                    trigger=trigger,
                    summary=f"{controller_label} {sub_res.status} ({sub_res.steps} ticks): {sub_res.reason}",
                    screenshot_ref=ref,
                    current_event_count=int(ctx.session_state.get("event_count", 0)),
                    sawtooth_reset=ok,
                )

        lines = [
            f"{controller_label} -> {sub_res.status} in {sub_res.steps} steps ({sub_res.duration_ms}ms): {sub_res.reason}",
            f"Post-action scene: {scene}",
        ]
        if warning:
            lines.append(f"[GUARDRAIL] {warning}")

        return ToolResult(
            ok=ok,
            output="\n".join(lines),
            data={
                "subloop": True,
                "controller": controller_label,
                "mode": "walk_to_point" if use_waypoint else "approach_target",
                "status": sub_res.status,
                "steps": sub_res.steps,
                "duration_ms": sub_res.duration_ms,
                "reason": sub_res.reason,
                "scene": scene,
                "telemetry": telemetry_rows,
            },
            image_refs=[ref] if ref else [],
            error_kind=None if ok else "fatal",
            error_message=None if ok else sub_res.reason,
            escalate=not ok,
        )

    return ToolSpec(
        name="run_navigation_controller",
        description=(
            "Move the player character smoothly via continuous virtual joystick. "
            "PREFER mode='walk_to_point' with exact (target_x_norm, target_y_norm) read from the cyan coordinate grid "
            "for straight-line visible doorways, corridors, coin piles, and boards (fast 1-2s visual-odometry arrival, zero wandering). "
            "Use mode='approach_target' only for moving NPCs or off-screen search."
        ),
        args_model=RunNavigationControllerArgs,
        handler=handle_nav_controller,
        risk_level="guarded",
        timeout_s=125.0,
        tags=["game", "subloop", "navigation_controller"],
    )


def build_atomic_fallback_tools(
    *,
    scrcpy_client: ScrcpyClient,
    blob_store: BlobStore,
    sash_manager: SashMemoryManager | None = None,
) -> list[ToolSpec]:
    """Low-level normalized escape-hatch tools (atomic_tap / atomic_swipe / atomic_wait)."""

    async def handle_tap(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, AtomicTapArgs)
        w, h = max(1, scrcpy_client.screen_width), max(1, scrcpy_client.screen_height)
        x = max(2, min(w - 3, int(round(args.x_norm * w))))
        y = max(2, min(h - 3, int(round(args.y_norm * h))))
        await asyncio.to_thread(scrcpy_client.tap, x, y)
        await asyncio.sleep(0.6)
        ref, jpg = _capture_snapshot_to_blob(scrcpy_client, blob_store)
        if sash_manager is not None:
            sash_manager.record_turn_feedback(
                ctx.session_state, action_signature=f"tap:{x},{y}", frame_bytes=jpg
            )
        return ToolResult(
            ok=True,
            output=f"Tapped ({x}, {y}) [norm=({args.x_norm:.2f}, {args.y_norm:.2f})] ({args.reason}).",
            data={"x": x, "y": y},
            image_refs=[ref] if ref else [],
        )

    async def handle_swipe(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, AtomicSwipeArgs)
        w, h = max(1, scrcpy_client.screen_width), max(1, scrcpy_client.screen_height)
        x1 = max(2, min(w - 3, int(round(args.x1_norm * w))))
        y1 = max(2, min(h - 3, int(round(args.y1_norm * h))))
        x2 = max(2, min(w - 3, int(round(args.x2_norm * w))))
        y2 = max(2, min(h - 3, int(round(args.y2_norm * h))))
        await asyncio.to_thread(scrcpy_client.swipe, x1, y1, x2, y2, duration_ms=args.duration_ms)
        await asyncio.sleep(0.6)
        ref, jpg = _capture_snapshot_to_blob(scrcpy_client, blob_store)
        if sash_manager is not None:
            sash_manager.record_turn_feedback(
                ctx.session_state, action_signature=f"swipe:{x1},{y1}->{x2},{y2}", frame_bytes=jpg
            )
        return ToolResult(
            ok=True,
            output=f"Swiped ({x1},{y1})->({x2},{y2}) ({args.reason}).",
            data={"from": [x1, y1], "to": [x2, y2]},
            image_refs=[ref] if ref else [],
        )

    async def handle_wait(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, AtomicWaitArgs)
        await asyncio.sleep(args.seconds)
        ref, _ = _capture_snapshot_to_blob(scrcpy_client, blob_store)
        return ToolResult(
            ok=True,
            output=f"Waited {args.seconds:.1f}s ({args.reason}).",
            data={"seconds": args.seconds},
            image_refs=[ref] if ref else [],
        )

    return [
        ToolSpec(
            name="atomic_tap",
            description="Fallback escape-hatch: tap a normalized screen coordinate (x_norm, y_norm in [0,1]). Prefer run_gui_controller first.",
            args_model=AtomicTapArgs,
            handler=handle_tap,
            risk_level="guarded",
            timeout_s=15.0,
            tags=["game", "atomic", "fallback"],
        ),
        ToolSpec(
            name="atomic_swipe",
            description="Fallback escape-hatch: swipe between normalized coordinates. Prefer run_gui_controller or run_navigation_controller first.",
            args_model=AtomicSwipeArgs,
            handler=handle_swipe,
            risk_level="guarded",
            timeout_s=15.0,
            tags=["game", "atomic", "fallback"],
        ),
        ToolSpec(
            name="atomic_wait",
            description="Wait for animations, hot updates, or loading screens to finish, then capture a fresh screenshot.",
            args_model=AtomicWaitArgs,
            handler=handle_wait,
            risk_level="safe",
            timeout_s=20.0,
            tags=["game", "atomic"],
        ),
    ]
