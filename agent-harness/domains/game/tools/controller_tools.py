from __future__ import annotations

import asyncio
import time
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from core.subloop import run_subloop
from domains.game.controller.gui_controller import GuiController, GuiGoal, encode_frame_jpeg
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.nav_controller import NavigationController, NavigationGoal
from domains.game.env.scrcpy_driver import ScrcpyClient
from domains.game.memory.sash_memory import PlanStep, SashMemoryManager
from storage.blob_store import BlobStore
from tools.schema import ToolContext, ToolResult, ToolSpec


SCENE_PROBE_QUESTIONS: dict[str, str] = {
    "town_overworld": (
        "Is the screen showing the outdoor isometric town overworld map with multiple wooden buildings, "
        "trees, and the central red-roofed clinic/church?"
    ),
    "clinic_indoor": (
        "Is the player character inside the indoor clinic with gray stone floor tiles, patient beds, "
        "wooden counter desk, or floor copper coins?"
    ),
    "modal_popup": (
        "Is a modal popup, reward overlay ('恭喜获得', '离线收入'), system notice ('提示'), "
        "or character story dialogue ('点击继续') currently blocking normal gameplay?"
    ),
}


def _classify_scene(probs: dict[str, float]) -> str:
    if probs.get("modal_popup", 0.0) >= 0.65:
        return "modal_popup"
    if probs.get("clinic_indoor", 0.0) >= 0.55 and probs.get("clinic_indoor", 0.0) >= probs.get("town_overworld", 0.0):
        return "clinic_indoor"
    if probs.get("town_overworld", 0.0) >= 0.55:
        return "town_overworld"
    return "unknown"


def _capture_snapshot_to_blob(
    scrcpy_client: ScrcpyClient,
    blob_store: BlobStore | None,
    *,
    resize_width: int = 480,
    jpeg_quality: int = 80,
) -> tuple[str | None, bytes | None]:
    frame = scrcpy_client.get_latest_frame(copy=True)
    if frame is None:
        return None, None
    jpg = encode_frame_jpeg(frame.bgr, resize_width=resize_width, jpeg_quality=jpeg_quality)
    if blob_store is None:
        return None, jpg
    ref = blob_store.put_bytes(jpg, ext="jpg")
    return ref, jpg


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
    max_steps: int = Field(default=6, ge=1, le=20)
    timeout_seconds: float = Field(default=22.0, gt=0.0, le=120.0)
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

    goal: str = Field(description="Navigation objective (e.g., walk to coin stack / NPC / doorway)")
    target_description: str = Field(description="Visual description of the target object or NPC")
    offscreen_hint: str = Field(default="", description="Coarse corridor/direction hint when target is off-screen")
    max_steps: int = Field(default=10, ge=1, le=30)
    timeout_seconds: float = Field(default=16.0, gt=0.0, le=120.0)
    arrival_distance_norm: float = Field(default=0.08, gt=0.01, lt=0.4)
    reached_prob_threshold: float = Field(default=0.80, gt=0.3, lt=1.0)


def build_observe_screen_tool(
    *,
    scrcpy_client: ScrcpyClient,
    jev_client: JevDecisionClient,
    blob_store: BlobStore,
    sash_manager: SashMemoryManager | None = None,
) -> ToolSpec:
    async def handle_observe(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, ObserveScreenArgs)
        ref, jpg = _capture_snapshot_to_blob(scrcpy_client, blob_store)
        if ref is None or jpg is None:
            return ToolResult(ok=False, output="No scrcpy frame available.", error_kind="transient", error_message="no_frame")

        scene = "unknown"
        probs: dict[str, float] = {}
        probe_ms = 0
        if args.probe_scene:
            probs, probe_ms = await jev_client.check_state(
                image_bytes=jpg, questions=SCENE_PROBE_QUESTIONS, image_format="jpg"
            )
            scene = _classify_scene(probs)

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
        description="Capture the latest live game screenshot and classify the active scene (town_overworld / clinic_indoor / modal_popup).",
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
) -> ToolSpec:
    """Expose GuiController as a standard SubLoop Tool in ToolRuntime (returns fresh terminal frame)."""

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

        # Capture fresh terminal screenshot + update SASH Meeting Rail
        ref, jpg = _capture_snapshot_to_blob(scrcpy_client, blob_store)
        scene = "unknown"
        if jpg is not None and blob_store is not None:
            try:
                probs, _ = await jev_client.check_state(
                    image_bytes=jpg, questions=SCENE_PROBE_QUESTIONS, image_format="jpg"
                )
                scene = _classify_scene(probs)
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
        ref, jpg = _capture_snapshot_to_blob(scrcpy_client, blob_store)
        scene = "unknown"
        if jpg is not None and blob_store is not None:
            try:
                probs, _ = await jev_client.check_state(
                    image_bytes=jpg, questions=SCENE_PROBE_QUESTIONS, image_format="jpg"
                )
                scene = _classify_scene(probs)
            except Exception:
                pass

        warning = ""
        if sash_manager is not None:
            sig = f"nav:{args.goal[:48]}"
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
                    summary=f"NavigationController {sub_res.status} ({sub_res.steps} steps): {sub_res.reason}",
                    screenshot_ref=ref,
                    current_event_count=int(ctx.session_state.get("event_count", 0)),
                    sawtooth_reset=ok,
                )

        lines = [
            f"NavigationController -> {sub_res.status} in {sub_res.steps} steps ({sub_res.duration_ms}ms): {sub_res.reason}",
            f"Post-action scene: {scene}",
        ]
        if warning:
            lines.append(f"[GUARDRAIL] {warning}")

        return ToolResult(
            ok=ok,
            output="\n".join(lines),
            data={
                "subloop": True,
                "controller": "navigation_controller",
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
        name="run_navigation_controller",
        description=(
            "Execute continuous virtual-joystick character movement and obstacle avoidance "
            "with instant modal-popup brake via Jev System One + 25 Hz scrcpy JoystickDriver. "
            "Returns a fresh terminal screenshot."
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
