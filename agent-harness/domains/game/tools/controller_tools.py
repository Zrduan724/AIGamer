from __future__ import annotations

import asyncio
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.subloop import run_subloop
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.tactical_controller import TacticalController
from domains.game.controller.tactical_policy import (
    JevTacticalPolicy,
    SkillKind,
    TacticalPolicy,
    TacticalTaskSpec,
    encode_frame_jpeg,
)
from domains.game.env.scrcpy_driver import ScrcpyClient
from domains.game.memory.sash_memory import PlanStep, SashMemoryManager
from domains.game.perception.motion import MotionStateEstimator, render_coordinate_grid_overlay
from domains.game.profile import GameProfile, load_game_profile
from storage.blob_store import BlobStore
from tools.schema import ToolContext, ToolResult, ToolSpec


def _build_motion_estimator(
    profile: GameProfile,
    *,
    min_displacement_px: float = 1.6,
    stuck_threshold: int = 4,
) -> MotionStateEstimator:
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
      - blob ref (with subtle [0.1..0.9] coordinate grid when `draw_grid=True`),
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


class DelegateTaskArgs(BaseModel):
    """
    System Two -> System One task-level delegation contract.

    System One (`TacticalController`) autonomously completes multi-step movement, UI taps,
    obstacle detours, and routine popup dismissals inside one closed loop, returning only when
    `completion_criteria` is satisfied or a genuine strategic impasse requires System Two.
    """

    objective: str = Field(
        description=(
            "Complete subtask to finish autonomously (e.g., 'Collect all visible copper coin stacks "
            "along the clinic corridor', 'Enter the clinic via the church medical bubble', "
            "'Dismiss all consecutive story dialogue boxes')."
        )
    )
    target_description: str = Field(
        description="Visual description of the primary target(s) to walk toward or tap."
    )
    completion_criteria: str = Field(
        default="",
        description=(
            "Single-condition fallback used when `completion_checks` is empty. "
            "Clear visual condition proving the delegated subtask is finished."
        ),
    )
    completion_checks: list[str] = Field(
        default_factory=list,
        description=(
            "Goal-level multi-condition completion contract (preferred over `completion_criteria`). "
            "Use for whole task chains, e.g. ['lumber mill panel is closed', "
            "'quest banner shows 3/3 and reward claimed', 'back on town overworld']. "
            "System One keeps executing until every check holds (or any, when completion_mode='any')."
        ),
    )
    completion_mode: Literal["all", "any"] = Field(
        default="all",
        description="Whether ALL completion_checks must hold ('all') or at least one ('any').",
    )
    skill: SkillKind | None = Field(
        default=None,
        description=(
            "Optional deterministic System One skill loop: "
            "'walk_to_target' (25 Hz joystick + visual-servo box locking + 2-strike obstacle recovery + dwell), "
            "'clear_popups' (dismiss all consecutive dialogue/reward popups until clear), "
            "'scroll_and_tap' (scroll list until target appears and tap it), "
            "'wait_and_collect' (wait out combat/animation until condition holds, claiming inline victory popups). "
            "If omitted, inferred automatically from `mode` and `objective`."
        ),
    )
    mode: Literal["auto", "spatial", "ui"] = Field(
        default="auto",
        description=(
            "Legacy hint used only when `skill` is omitted: 'spatial' -> walk_to_target, "
            "'ui' -> clear_popups/scroll_and_tap, 'auto' -> inferred from objective."
        ),
    )
    hint: str = Field(
        default="",
        description="Optional concise tactical hint (e.g., doorway direction or button location).",
    )
    waypoints: list[tuple[float, float]] = Field(
        default_factory=list,
        description=(
            "Optional initial screen-space polyline [(x1, y1), (x2, y2), ...] in [0.05..0.95]x[0.08..0.92] "
            "for immediate 25 Hz optical-flow traversal before S1-A verifies completion or continues."
        ),
    )
    dwell_seconds: float = Field(
        default=0.0,
        ge=0.0,
        le=6.0,
        description=(
            "Optional seconds to stand still on the destination floor pad after arriving "
            "(use 1.5–2.5s for construction pads, recruitment trigger circles, or deposit zones)."
        ),
    )
    avatar_center_norm: tuple[float, float] | None = Field(
        default=None,
        description="Optional player character screen position if not near center (0.50, 0.50).",
    )
    auto_dismiss_popups: bool = Field(
        default=True,
        description="Allow System One to claim/close routine reward or dialogue popups inline.",
    )
    allow_exploration: bool = Field(
        default=True,
        description=(
            "Allow safe recovery primitives (`close_panel`, `back`) on unfamiliar screens. "
            "These never spend money or rare currency."
        ),
    )
    max_steps: int = Field(default=500, ge=1, le=10000)
    timeout_seconds: float = Field(default=600.0, gt=0.0, le=3600.0)


class AtomicTapArgs(BaseModel):
    x_norm: float = Field(ge=0.0, le=1.0, description="Normalized X coordinate (0.0=left, 1.0=right)")
    y_norm: float = Field(ge=0.0, le=1.0, description="Normalized Y coordinate (0.0=top, 1.0=bottom)")
    reason: str = Field(default="direct UI tap")
    settle_seconds: float = Field(
        default=0.75,
        ge=0.15,
        le=4.0,
        description="Wait briefly after tapping (loading screens are automatically waited out up to 4.5s).",
    )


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
            return ToolResult(
                ok=False,
                output="No scrcpy frame available.",
                error_kind="transient",
                error_message="no_frame",
            )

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
            output=(
                f"Observed live frame ({scrcpy_client.screen_width}x{scrcpy_client.screen_height}). "
                f"Scene={scene} ({prob_str}, probe={probe_ms}ms)."
            ),
            data={"scene": scene, "probs": probs, "probe_ms": probe_ms},
            image_refs=[ref],
        )

    return ToolSpec(
        name="observe_screen",
        description=(
            "Capture the latest live game screenshot and classify the active scene "
            f"({active_profile.scene_names_summary()})."
        ),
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


def build_delegate_task_tool(
    *,
    scrcpy_client: ScrcpyClient,
    jev_client: JevDecisionClient,
    policy: TacticalPolicy | None = None,
    blob_store: BlobStore | None = None,
    sash_manager: SashMemoryManager | None = None,
    profile: GameProfile | None = None,
) -> ToolSpec:
    """
    Expose the unified System One `TacticalController` as a single high-level `delegate_task` tool.

    Pluggable S1-A policy defaults to `JevTacticalPolicy(jev_client)` and accepts any
    `TacticalPolicy` implementation (e.g., a future Fast VLM policy) with zero interface changes.
    """
    active_profile = profile or load_game_profile()
    active_policy: TacticalPolicy = policy or JevTacticalPolicy(jev_client)
    probe_questions = active_profile.scene_probe_questions()

    async def handle_delegate_task(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, DelegateTaskArgs)
        avatar_center = args.avatar_center_norm or active_profile.joystick.avatar_center_norm
        task_spec = TacticalTaskSpec(
            objective=args.objective,
            target_description=args.target_description,
            completion_criteria=args.completion_criteria
            or ("; ".join(args.completion_checks) if args.completion_checks else args.objective),
            completion_checks=list(args.completion_checks),
            completion_mode=args.completion_mode,
            skill=args.skill,
            mode=args.mode,
            hint=args.hint,
            waypoints=[(float(x), float(y)) for x, y in args.waypoints],
            dwell_seconds=args.dwell_seconds,
            avatar_center_norm=avatar_center,
            anchor_norm=active_profile.joystick.anchor_norm,
            radius_norm=active_profile.joystick.radius_norm,
            scroll_region_norm=active_profile.joystick.scroll_region_norm,
            auto_dismiss_popups=args.auto_dismiss_popups,
            allow_exploration=args.allow_exploration,
            app_package_name=active_profile.package_name,
            popup_examples_hint=active_profile.perception.popup_examples_hint,
            popup_close_hint=active_profile.perception.popup_close_hint,
        )
        ctrl = TacticalController(
            scrcpy_client=scrcpy_client,
            policy=active_policy,
            task=task_spec,
            motion_estimator=_build_motion_estimator(active_profile),
            blob_store=blob_store,
        )
        sub_res = await run_subloop(
            ctrl,
            tracer=ctx.tracer,
            parent_span_id=ctx.parent_span_id,
            cancel=ctx.cancel,
            max_steps=args.max_steps,
            timeout_seconds=max(180.0, float(args.timeout_seconds)),
            parent_budget=ctx.budget,
            attributes={
                "controller": "tactical_controller",
                "policy": active_policy.name,
                "mode": args.mode,
                "goal": args.objective,
            },
        )
        ok = sub_res.status == "success"

        # Capture fresh terminal screenshot + classify post-task scene + update SASH Meeting Rail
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
            sig = f"task:{args.mode}:{args.objective[:48]}"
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
                    stage=f"task:{args.objective[:36]}",
                    scene=eff_scene,
                    trigger=trigger,
                    summary=(
                        f"TacticalController({active_policy.name}) {sub_res.status} "
                        f"({sub_res.steps} steps, subactions={ctrl.memory.subactions_completed}, "
                        f"popups={ctrl.memory.popups_dismissed}): {sub_res.reason}"
                    ),
                    screenshot_ref=ref,
                    current_event_count=int(ctx.session_state.get("event_count", 0)),
                    sawtooth_reset=ok,
                )

        lines = [
            f"TacticalController({active_policy.name}) -> {sub_res.status} in {sub_res.steps} steps "
            f"({sub_res.duration_ms}ms): {sub_res.reason}",
            f"Progress: subactions={ctrl.memory.subactions_completed}, "
            f"popups_dismissed={ctrl.memory.popups_dismissed}, "
            f"net_disp=({ctrl.memory.cumulative_dx_px:.0f},{ctrl.memory.cumulative_dy_px:.0f})px",
            f"Post-task scene: {scene}",
        ]
        if warning:
            lines.append(f"[GUARDRAIL] {warning}")

        return ToolResult(
            ok=ok,
            output="\n".join(lines),
            data={
                "subloop": True,
                "controller": "tactical_controller",
                "policy": active_policy.name,
                "mode": args.mode,
                "status": sub_res.status,
                "steps": sub_res.steps,
                "duration_ms": sub_res.duration_ms,
                "reason": sub_res.reason,
                "scene": scene,
                "memory": ctrl.memory.to_policy_dict(),
                "telemetry": [t.__dict__ for t in ctrl.telemetry],
            },
            image_refs=[ref] if ref else [],
            error_kind=None if ok else "fatal",
            error_message=None if ok else sub_res.reason,
            escalate=not ok,
        )

    return ToolSpec(
        name="delegate_task",
        description=(
            "Delegate a complete multi-step subtask to the autonomous System One TacticalController "
            "(handles 25 Hz joystick movement, multi-waypoint polylines, local obstacle wall-slide, "
            "UI taps/scrolling, screen drag/pan, and inline reward/dialogue popup dismissal). Returns a fresh "
            "terminal screenshot once the subtask is done or a genuine impasse occurs."
        ),
        args_model=DelegateTaskArgs,
        handler=handle_delegate_task,
        risk_level="guarded",
        timeout_s=3600.0,
        tags=["game", "subloop", "tactical_controller"],
    )


def _is_dark_loading(bgr: Any) -> bool:
    h, _ = bgr.shape[:2]
    top = bgr[: int(h * 0.25), :]
    bot = bgr[int(h * 0.75) :, :]
    return float(0.5 * (top.mean() + bot.mean())) < 14.0 and float(bgr.mean()) < 26.0


async def _wait_out_loading(scrcpy_client: ScrcpyClient, *, max_wait_s: float = 4.5) -> int:
    import time

    t0 = time.monotonic()
    deadline = t0 + max_wait_s
    saw_loading = False
    while time.monotonic() < deadline:
        frame = scrcpy_client.get_latest_frame(copy=False)
        if frame is None:
            await asyncio.sleep(0.15)
            continue
        if _is_dark_loading(frame.bgr):
            saw_loading = True
            await asyncio.sleep(0.25)
            continue
        if saw_loading:
            await asyncio.sleep(0.35)
            break
        break
    return int((time.monotonic() - t0) * 1000) if saw_loading else 0


def build_atomic_fallback_tools(
    *,
    scrcpy_client: ScrcpyClient,
    blob_store: BlobStore,
    sash_manager: SashMemoryManager | None = None,
    jev_client: JevDecisionClient | None = None,
    profile: GameProfile | None = None,
) -> list[ToolSpec]:
    """
    First-class single-step UI / swipe / wait tools for System Two (`tap_ui` + `atomic_tap` alias).

    `tap_ui` automatically waits out dark scene-transition loading screens, probes the updated
    scene via Jev, and promotes SASH scene-change milestones so System Two never wastes a turn
    calling `atomic_wait` after tapping a door/battle/settlement button.
    """
    active_profile = profile or load_game_profile()
    probe_questions = active_profile.scene_probe_questions()

    async def handle_tap(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, AtomicTapArgs)
        x = int(round(args.x_norm * scrcpy_client.screen_width))
        y = int(round(args.y_norm * scrcpy_client.screen_height))
        await asyncio.to_thread(scrcpy_client.tap, x, y)
        await asyncio.sleep(args.settle_seconds)
        loading_ms = await _wait_out_loading(scrcpy_client)
        ref, jpg = _capture_snapshot_to_blob(
            scrcpy_client,
            blob_store,
            avatar_center_norm=active_profile.joystick.avatar_center_norm,
        )

        scene = "unknown"
        if jpg is not None and jev_client is not None and probe_questions:
            try:
                probs, _ = await jev_client.check_state(
                    image_bytes=jpg, questions=probe_questions, image_format="jpg"
                )
                scene = active_profile.classify_scene(probs)
            except Exception:
                pass

        warn = ""
        if sash_manager is not None:
            warn = sash_manager.record_turn_feedback(
                ctx.session_state,
                action_signature=f"tap:{round(args.x_norm, 2)}:{round(args.y_norm, 2)}",
                frame_bytes=jpg,
            )
            ws = sash_manager.get_state(ctx.session_state)
            prev_scene = ws.current_scene
            eff_scene = scene if scene != "unknown" else prev_scene
            ws.current_scene = eff_scene
            if ref is not None and scene != "unknown" and scene != prev_scene:
                sash_manager.promote_milestone(
                    ctx.session_state,
                    stage=f"tap_ui:{args.reason[:32]}",
                    scene=eff_scene,
                    trigger="scene_change",
                    summary=f"tap_ui({args.x_norm:.2f},{args.y_norm:.2f}) transitioned {prev_scene} -> {eff_scene}",
                    screenshot_ref=ref,
                    current_event_count=int(ctx.session_state.get("event_count", 0)),
                    sawtooth_reset=True,
                )

        load_note = f", waited_loading={loading_ms}ms" if loading_ms else ""
        scene_note = f", scene={scene}" if scene != "unknown" else ""
        out = f"Tapped ({x},{y}) [{args.reason}]{load_note}{scene_note}." + (
            f"\n[GUARDRAIL] {warn}" if warn else ""
        )
        return ToolResult(
            ok=True,
            output=out,
            data={"x": x, "y": y, "loading_ms": loading_ms, "scene": scene},
            image_refs=[ref] if ref else [],
        )

    async def handle_swipe(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, AtomicSwipeArgs)
        w, h = scrcpy_client.screen_width, scrcpy_client.screen_height
        x1, y1 = int(round(args.x1_norm * w)), int(round(args.y1_norm * h))
        x2, y2 = int(round(args.x2_norm * w)), int(round(args.y2_norm * h))
        await asyncio.to_thread(scrcpy_client.swipe, x1, y1, x2, y2, duration_ms=args.duration_ms, steps=12)
        await asyncio.sleep(0.65)
        ref, jpg = _capture_snapshot_to_blob(
            scrcpy_client,
            blob_store,
            avatar_center_norm=active_profile.joystick.avatar_center_norm,
        )
        warn = (
            sash_manager.record_turn_feedback(
                ctx.session_state,
                action_signature=f"swipe:{round(args.x1_norm, 1)}:{round(args.y1_norm, 1)}",
                frame_bytes=jpg,
            )
            if sash_manager is not None
            else ""
        )
        out = f"Atomic swipe ({x1},{y1})->({x2},{y2}) [{args.reason}]." + (
            f"\n[GUARDRAIL] {warn}" if warn else ""
        )
        return ToolResult(ok=True, output=out, image_refs=[ref] if ref else [])

    async def handle_wait(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, AtomicWaitArgs)
        await asyncio.sleep(args.seconds)
        ref, _ = _capture_snapshot_to_blob(
            scrcpy_client,
            blob_store,
            avatar_center_norm=active_profile.joystick.avatar_center_norm,
        )
        return ToolResult(
            ok=True,
            output=f"Waited {args.seconds:.1f}s ({args.reason}).",
            image_refs=[ref] if ref else [],
        )

    return [
        ToolSpec(
            name="tap_ui",
            description=(
                "First-class single-step UI tap at normalized screen coordinates (x_norm, y_norm in [0,1]). "
                "USE THIS DIRECTLY whenever a button, icon, building bubble, quest banner, or close X is "
                "clearly visible on screen and tapping it opens a new panel or switches scenes (0.7s, "
                "automatically waits out dark loading screens and refreshes scene classification)."
            ),
            args_model=AtomicTapArgs,
            handler=handle_tap,
            risk_level="guarded",
            timeout_s=20.0,
            tags=["game", "ui", "tap"],
        ),
        ToolSpec(
            name="atomic_tap",
            description="Alias for `tap_ui`: single-step normalized coordinate tap with loading-screen auto-wait.",
            args_model=AtomicTapArgs,
            handler=handle_tap,
            risk_level="guarded",
            timeout_s=20.0,
            tags=["game", "atomic", "tap"],
        ),
        ToolSpec(
            name="atomic_swipe",
            description="Drag/swipe between two normalized screen coordinates (map pan, list scroll, or launcher gesture).",
            args_model=AtomicSwipeArgs,
            handler=handle_swipe,
            risk_level="guarded",
            timeout_s=15.0,
            tags=["game", "atomic"],
        ),
        ToolSpec(
            name="atomic_wait",
            description="Wait for an animation or countdown, then return a fresh screenshot.",
            args_model=AtomicWaitArgs,
            handler=handle_wait,
            risk_level="safe",
            timeout_s=20.0,
            tags=["game", "atomic"],
        ),
    ]
