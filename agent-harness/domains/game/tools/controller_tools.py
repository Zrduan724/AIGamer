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
from domains.game.env.scrcpy_client import ScrcpyClient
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


def _encode_bgr_to_blob(
    bgr: Any,
    blob_store: BlobStore | None,
    *,
    resize_width: int = 480,
    jpeg_quality: int = 80,
    draw_grid: bool = True,
    avatar_center_norm: tuple[float, float] = (0.50, 0.50),
) -> tuple[str | None, bytes]:
    raw_jpg = encode_frame_jpeg(bgr, resize_width=resize_width, jpeg_quality=jpeg_quality)
    if blob_store is None:
        return None, raw_jpg
    display_jpg = (
        render_coordinate_grid_overlay(
            bgr,
            resize_width=resize_width,
            jpeg_quality=jpeg_quality,
            avatar_center_norm=avatar_center_norm,
        )
        if draw_grid
        else raw_jpg
    )
    ref = blob_store.put_bytes(display_jpg, ext="jpg")
    return ref, raw_jpg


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
      - raw clean JPEG bytes (for scene probes & perceptual signatures).
    """
    frame = scrcpy_client.get_latest_frame(copy=True)
    if frame is None:
        return None, None
    return _encode_bgr_to_blob(
        frame.bgr,
        blob_store,
        resize_width=resize_width,
        jpeg_quality=jpeg_quality,
        draw_grid=draw_grid,
        avatar_center_norm=avatar_center_norm,
    )


class TransientWindowSampler:
    """
    Background salient-frame sampler during any tool execution window [t_start, t_end].

    Polls the in-memory 30 Hz `ScrcpyClient` stream at ~4 Hz using cheap 64x64 grayscale
    thumbnails (< 0.5 ms), retaining intermediate frames so if a transient UI event
    (brief 1.2s camera pan, toast warning, guide pulse) flashed and vanished before
    tool completion, the frame with maximum MAD vs the terminal frame is surfaced to S2.
    """

    def __init__(
        self,
        scrcpy_client: ScrcpyClient,
        *,
        sample_interval_s: float = 0.25,
        min_mad_threshold: float = 16.0,
        max_samples: int = 24,
    ) -> None:
        self.scrcpy_client = scrcpy_client
        self.sample_interval_s = sample_interval_s
        self.min_mad_threshold = min_mad_threshold
        self.max_samples = max_samples
        self._samples: list[tuple[float, Any, Any]] = []  # (rel_s, small_gray, bgr)
        self._task: asyncio.Task[None] | None = None
        self._t0 = 0.0

    @staticmethod
    def _thumb(bgr: Any) -> Any:
        import cv2
        import numpy as np

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)

    @staticmethod
    def _is_black_frame(thumb: Any) -> bool:
        return float(thumb.mean()) < 18.0

    async def _poll_loop(self) -> None:
        while True:
            await asyncio.sleep(self.sample_interval_s)
            fr = self.scrcpy_client.get_latest_frame(copy=True)
            if fr is None:
                continue
            th = self._thumb(fr.bgr)
            if self._is_black_frame(th):
                continue
            rel_s = round(asyncio.get_running_loop().time() - self._t0, 2)
            self._samples.append((rel_s, th, fr.bgr))
            if len(self._samples) > self.max_samples:
                # Thin older samples evenly while keeping recent ones
                del self._samples[1 : len(self._samples) // 2 : 2]

    def start(self) -> None:
        self._samples.clear()
        self._t0 = asyncio.get_running_loop().time()
        self._task = asyncio.create_task(self._poll_loop())

    async def stop_and_pick_peak(self, terminal_bgr: Any) -> tuple[float, Any, float] | None:
        """Stop sampling and return `(rel_s, peak_bgr, mad)` if a salient intermediate frame occurred."""
        import numpy as np

        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if not self._samples or terminal_bgr is None:
            return None
        term_thumb = self._thumb(terminal_bgr)
        best: tuple[float, Any, float] | None = None
        for rel_s, th, bgr in self._samples:
            mad = float(np.mean(np.abs(th - term_thumb)))
            if mad >= self.min_mad_threshold and (best is None or mad > best[2]):
                best = (rel_s, bgr, mad)
        return best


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
                    frame_or_bytes=jpg,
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
                    frame_or_bytes=jpg,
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
        sampler = TransientWindowSampler(scrcpy_client)
        sampler.start()
        try:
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
        finally:
            end_frame = scrcpy_client.get_latest_frame(copy=True)
            peak = await sampler.stop_and_pick_peak(end_frame.bgr if end_frame is not None else None)
        ok = sub_res.status == "success"

        # Capture fresh terminal screenshot + optional salient transient peak frame
        peak_ref: str | None = None
        peak_note = ""
        if peak is not None and blob_store is not None:
            peak_rel_s, peak_bgr, peak_mad = peak
            peak_ref, _ = _encode_bgr_to_blob(
                peak_bgr,
                blob_store,
                avatar_center_norm=active_profile.joystick.avatar_center_norm,
            )
            peak_note = f"Captured salient mid-action transient frame at +{peak_rel_s:.2f}s (MAD={peak_mad:.1f} vs end)."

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
            novel = sash_manager.is_novel_view(ctx.session_state, jpg)
            if ref is not None and (ok or eff_scene != prev_scene or sub_res.status == "escalated" or novel):
                trigger: Literal["scene_change", "stage_done", "escalation", "novel_region"] = (
                    "scene_change"
                    if eff_scene != prev_scene
                    else ("stage_done" if ok else ("novel_region" if novel else "escalation"))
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
                    sawtooth_reset=(ok or eff_scene != prev_scene),
                    frame_or_bytes=jpg,
                )

        lines = [
            f"TacticalController({active_policy.name}) -> {sub_res.status} in {sub_res.steps} steps "
            f"({sub_res.duration_ms}ms): {sub_res.reason}",
            f"Progress: subactions={ctrl.memory.subactions_completed}, "
            f"popups_dismissed={ctrl.memory.popups_dismissed}, "
            f"net_disp=({ctrl.memory.cumulative_dx_px:.0f},{ctrl.memory.cumulative_dy_px:.0f})px",
            f"Post-task scene: {scene}",
        ]
        if peak_note:
            lines.append(peak_note)
        if warning:
            lines.append(f"[GUARDRAIL] {warning}")

        image_refs = [r for r in (peak_ref, ref) if r]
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
                "transient_peak_ref": peak_ref,
                "memory": ctrl.memory.to_policy_dict(),
                "telemetry": [t.__dict__ for t in ctrl.telemetry],
            },
            image_refs=image_refs,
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
        sampler = TransientWindowSampler(scrcpy_client, sample_interval_s=0.22, min_mad_threshold=15.0)
        sampler.start()
        try:
            await asyncio.to_thread(scrcpy_client.tap, x, y)
            await asyncio.sleep(args.settle_seconds)
            loading_ms = await _wait_out_loading(scrcpy_client)
        finally:
            end_frame = scrcpy_client.get_latest_frame(copy=True)
            peak = await sampler.stop_and_pick_peak(end_frame.bgr if end_frame is not None else None)

        peak_ref: str | None = None
        peak_note = ""
        peak_bgr: Any = None
        if peak is not None and blob_store is not None:
            peak_rel_s, peak_bgr, peak_mad = peak
            peak_ref, _ = _encode_bgr_to_blob(
                peak_bgr,
                blob_store,
                avatar_center_norm=active_profile.joystick.avatar_center_norm,
            )
            peak_note = (
                f" | Captured TRANSIENT mid-action view at +{peak_rel_s:.2f}s "
                f"(MAD={peak_mad:.1f} vs settled frame — this flash occurred BEFORE snapping back; "
                f"note the exact direction/landmarks shown in it before acting)."
            )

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
            if peak_ref is not None and peak_bgr is not None:
                sash_manager.promote_milestone(
                    ctx.session_state,
                    stage=f"transient:{args.reason[:28]}",
                    scene=eff_scene,
                    trigger="transient_peak",
                    summary=f"Transient camera/UI peak after tap_ui({args.x_norm:.2f},{args.y_norm:.2f}): {args.reason}",
                    screenshot_ref=peak_ref,
                    current_event_count=int(ctx.session_state.get("event_count", 0)),
                    sawtooth_reset=False,
                    frame_or_bytes=peak_bgr,
                )
            elif ref is not None and (
                (scene != "unknown" and scene != prev_scene)
                or sash_manager.is_novel_view(ctx.session_state, jpg)
            ):
                trig: Literal["scene_change", "novel_region"] = (
                    "scene_change" if (scene != "unknown" and scene != prev_scene) else "novel_region"
                )
                sash_manager.promote_milestone(
                    ctx.session_state,
                    stage=f"tap_ui:{args.reason[:32]}",
                    scene=eff_scene,
                    trigger=trig,
                    summary=f"tap_ui({args.x_norm:.2f},{args.y_norm:.2f}) -> {eff_scene}",
                    screenshot_ref=ref,
                    current_event_count=int(ctx.session_state.get("event_count", 0)),
                    sawtooth_reset=(trig == "scene_change"),
                    frame_or_bytes=jpg,
                )

        load_note = f", waited_loading={loading_ms}ms" if loading_ms else ""
        scene_note = f", scene={scene}" if scene != "unknown" else ""
        out = f"Tapped ({x},{y}) [{args.reason}]{load_note}{scene_note}{peak_note}." + (
            f"\n[GUARDRAIL] {warn}" if warn else ""
        )
        image_refs = [r for r in (peak_ref, ref) if r]
        return ToolResult(
            ok=True,
            output=out,
            data={"x": x, "y": y, "loading_ms": loading_ms, "scene": scene, "transient_peak_ref": peak_ref},
            image_refs=image_refs,
        )

    async def handle_swipe(args: BaseModel, ctx: ToolContext) -> ToolResult:
        assert isinstance(args, AtomicSwipeArgs)
        w, h = scrcpy_client.screen_width, scrcpy_client.screen_height
        x1, y1 = int(round(args.x1_norm * w)), int(round(args.y1_norm * h))
        x2, y2 = int(round(args.x2_norm * w)), int(round(args.y2_norm * h))
        sampler = TransientWindowSampler(scrcpy_client, sample_interval_s=0.22, min_mad_threshold=15.0)
        sampler.start()
        try:
            await asyncio.to_thread(scrcpy_client.swipe, x1, y1, x2, y2, duration_ms=args.duration_ms, steps=12)
            await asyncio.sleep(0.65)
        finally:
            end_frame = scrcpy_client.get_latest_frame(copy=True)
            peak = await sampler.stop_and_pick_peak(end_frame.bgr if end_frame is not None else None)

        peak_ref: str | None = None
        if peak is not None and blob_store is not None:
            _, peak_bgr, _ = peak
            peak_ref, _ = _encode_bgr_to_blob(
                peak_bgr,
                blob_store,
                avatar_center_norm=active_profile.joystick.avatar_center_norm,
            )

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
        if sash_manager is not None and ref is not None and sash_manager.is_novel_view(ctx.session_state, jpg):
            ws = sash_manager.get_state(ctx.session_state)
            sash_manager.promote_milestone(
                ctx.session_state,
                stage=f"swipe:{args.reason[:28]}",
                scene=ws.current_scene,
                trigger="novel_region",
                summary=f"Swipe revealed new area: {args.reason}",
                screenshot_ref=ref,
                current_event_count=int(ctx.session_state.get("event_count", 0)),
                sawtooth_reset=False,
                frame_or_bytes=jpg,
            )
        out = f"Atomic swipe ({x1},{y1})->({x2},{y2}) [{args.reason}]." + (
            f"\n[GUARDRAIL] {warn}" if warn else ""
        )
        image_refs = [r for r in (peak_ref, ref) if r]
        return ToolResult(ok=True, output=out, image_refs=image_refs)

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
