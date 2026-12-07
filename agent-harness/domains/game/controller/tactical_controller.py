from __future__ import annotations

import asyncio
import hashlib
import math
import time
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import SubLoopExecutor, SubLoopStepOutcome, run_subloop
from domains.game.controller.tactical_policy import (
    LocalTaskMemory,
    TacticalDecision,
    TacticalPolicy,
    TacticalTaskSpec,
    encode_frame_jpeg,
)
from domains.game.controller.waypoint_controller import WaypointGoal, WaypointWalkController
from domains.game.env.scrcpy_driver import JoystickDriver, ScrcpyClient
from domains.game.perception.motion import MotionStateEstimator
from storage.blob_store import BlobStore


@dataclass
class TacticalStepTelemetry:
    step: int
    policy: str
    decide_ms: int
    kind: str
    confidence: float
    goal_completed_prob: float
    target_visible_prob: float
    popup_blocking_prob: float
    status: str
    reason: str
    sub_detail: str = ""


class TacticalController(SubLoopExecutor):
    """
    Unified Two-Layer System One Tactical Controller (S1-A Brain + S1-B Motor Reflex).

    Responsibilities:
      - S1-A (TacticalPolicy, ~0.5–2 Hz): inspects the live screen + ephemeral `LocalTaskMemory`,
        selects the next tactical step (walk_polyline, tap, dismiss_popup, scroll, wait, done, escalate).
      - S1-B (WaypointWalkController + ScrcpyClient touch primitives, 11–25 Hz): executes smooth
        multi-point joystick movement with optical-flow odometry, ±48° local wall-slide recovery,
        and <90 ms modal popup braking.
      - Proactive Completion Contract: keeps running autonomously across multiple pickups,
        obstacle detours, and routine popups until `completion_criteria` is verified done or a
        genuine strategic impasse is confirmed.
    """

    name = "tactical_controller"

    def __init__(
        self,
        *,
        scrcpy_client: ScrcpyClient,
        policy: TacticalPolicy,
        task: TacticalTaskSpec,
        joystick: JoystickDriver | None = None,
        motion_estimator: MotionStateEstimator | None = None,
        blob_store: BlobStore | None = None,
        waypoint_tick_ms: int = 90,
        max_waypoint_ticks: int = 200,
    ) -> None:
        self.scrcpy_client = scrcpy_client
        self.policy = policy
        self.task = task
        self._joystick = joystick
        self._motion_estimator = motion_estimator
        self._blob_store = blob_store
        self._waypoint_tick_ms = waypoint_tick_ms
        self._max_waypoint_ticks = max_waypoint_ticks
        self.memory = LocalTaskMemory()
        self.telemetry: list[TacticalStepTelemetry] = []
        self._initial_waypoints_consumed = False
        self._last_frame_bgr: np.ndarray | None = None
        self._last_tap_px: tuple[int, int] | None = None

    def _save_step_frame(self, bgr: np.ndarray) -> str | None:
        if self._blob_store is None:
            return None
        try:
            jpg = encode_frame_jpeg(
                bgr, resize_width=self.task.resize_width, jpeg_quality=self.task.jpeg_quality
            )
            return self._blob_store.put_bytes(jpg, ext="jpg")
        except Exception:
            return None

    @staticmethod
    def _decision_trace_meta(
        dec: TacticalDecision,
        *,
        frame_ref: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        meta: dict[str, Any] = dict(extra or {})
        meta["decision"] = {
            "kind": dec.kind,
            "raw_action": dec.raw_action,
            "confidence": round(dec.confidence, 3),
            "goal_completed_prob": round(dec.goal_completed_prob, 3),
            "target_visible_prob": round(dec.target_visible_prob, 3),
            "popup_blocking_prob": round(dec.popup_blocking_prob, 3),
            "tap_norm": [round(dec.tap_norm[0], 3), round(dec.tap_norm[1], 3)] if dec.tap_norm else None,
            "waypoints": [[round(x, 3), round(y, 3)] for x, y in dec.waypoints] if dec.waypoints else [],
            "reason": dec.reason,
        }
        if frame_ref is not None:
            meta["frame_ref"] = frame_ref
        if "jev_trace" in dec.metadata:
            meta["jev"] = dec.metadata["jev_trace"]
        return meta

    def _norm_to_px(self, x_norm: float, y_norm: float) -> tuple[int, int]:
        w = max(1, self.scrcpy_client.screen_width)
        h = max(1, self.scrcpy_client.screen_height)
        x = max(2, min(w - 3, int(round(x_norm * w))))
        y = max(2, min(h - 3, int(round(y_norm * h))))
        return x, y

    @staticmethod
    def _frame_hash(bgr: np.ndarray) -> str:
        small = cv2.resize(bgr, (32, 32), interpolation=cv2.INTER_AREA)
        return hashlib.sha1(small.tobytes()).hexdigest()[:12]

    @staticmethod
    def _frame_mad(a: np.ndarray, b: np.ndarray) -> float:
        """Mean absolute pixel difference (0-255) on downsampled thumbnails to detect static screens despite idle animations."""
        sa = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        sb = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        return float(np.mean(np.abs(sa - sb)))

    @staticmethod
    def _is_dark_loading_screen(bgr: np.ndarray) -> bool:
        """Detect black/logo scene-transition loading screens."""
        h, _ = bgr.shape[:2]
        top = bgr[: int(h * 0.25), :]
        bot = bgr[int(h * 0.75) :, :]
        perimeter_luma = float(0.5 * (top.mean() + bot.mean()))
        overall_luma = float(bgr.mean())
        return perimeter_luma < 14.0 and overall_luma < 26.0

    async def _wait_out_loading_screen(self, *, max_wait_s: float = 4.5) -> int:
        t0 = time.monotonic()
        deadline = t0 + max_wait_s
        saw_loading = False
        while time.monotonic() < deadline:
            frame = self.scrcpy_client.get_latest_frame(copy=False)
            if frame is None:
                await asyncio.sleep(0.15)
                continue
            if self._is_dark_loading_screen(frame.bgr):
                saw_loading = True
                await asyncio.sleep(0.25)
                continue
            if saw_loading:
                await asyncio.sleep(0.35)
                break
            break
        return int((time.monotonic() - t0) * 1000) if saw_loading else 0

    async def _scroll(self, direction: str) -> str:
        x1n, y1n, x2n, y2n = self.task.scroll_region_norm
        w = max(1, self.scrcpy_client.screen_width)
        h = max(1, self.scrcpy_client.screen_height)
        mx = int(round(0.5 * (x1n + x2n) * w))
        top_y = int(round(y1n * h))
        bot_y = int(round(y2n * h))
        if direction == "scroll_down":
            await asyncio.to_thread(
                self.scrcpy_client.swipe, mx, bot_y, mx, top_y, duration_ms=340, steps=12
            )
            return f"scroll_down({mx},{bot_y}->{mx},{top_y})"
        await asyncio.to_thread(
            self.scrcpy_client.swipe, mx, top_y, mx, bot_y, duration_ms=340, steps=12
        )
        return f"scroll_up({mx},{top_y}->{mx},{bot_y})"

    async def _drag_viewport(self, direction: str) -> str:
        """
        Drag/pan the viewport in the requested compass direction.

        Note the natural touch-pan inversion: to pan the camera East (+X), a finger drags
        West (-X) across the center of the screen.
        """
        from domains.game.controller.jev_client import DIRECTION_TO_DEG

        w = max(1, self.scrcpy_client.screen_width)
        h = max(1, self.scrcpy_client.screen_height)
        deg = DIRECTION_TO_DEG.get(direction, 90.0)
        rad = math.radians(deg)
        # Viewport move (dx_view, dy_view) requires finger drag in (-dx_view, -dy_view)
        finger_dx = -math.sin(rad) * 0.28 * w
        finger_dy = math.cos(rad) * 0.22 * h
        cx, cy = 0.50 * w, 0.50 * h
        x1 = max(int(0.10 * w), min(int(0.90 * w), int(round(cx - finger_dx * 0.5))))
        y1 = max(int(0.18 * h), min(int(0.82 * h), int(round(cy - finger_dy * 0.5))))
        x2 = max(int(0.10 * w), min(int(0.90 * w), int(round(cx + finger_dx * 0.5))))
        y2 = max(int(0.18 * h), min(int(0.82 * h), int(round(cy + finger_dy * 0.5))))
        await asyncio.to_thread(
            self.scrcpy_client.swipe, x1, y1, x2, y2, duration_ms=380, steps=14
        )
        return f"drag({direction}:{x1},{y1}->{x2},{y2})"

    def _clone_motion_estimator(self) -> MotionStateEstimator:
        if self._motion_estimator is not None:
            return MotionStateEstimator(
                min_displacement_px=self._motion_estimator.min_displacement_px,
                dark_overlay_ratio=self._motion_estimator.dark_overlay_ratio,
                dark_overlay_max_luma=self._motion_estimator.dark_overlay_max_luma,
                stuck_threshold=self._motion_estimator.stuck_threshold,
                banner_config=dict(self._motion_estimator.banner_config),
            )
        return MotionStateEstimator(min_displacement_px=1.6, stuck_threshold=4)

    async def _run_waypoint_leg(
        self,
        waypoints: list[tuple[float, float]],
        *,
        reason: str,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> tuple[str, str, dict[str, Any]]:
        """Execute a 1..N point polyline via S1-B (`WaypointWalkController`)."""
        goal = WaypointGoal(
            target_x_norm=waypoints[0][0],
            target_y_norm=waypoints[0][1],
            waypoints=list(waypoints),
            reason=reason,
            avatar_x_norm=self.task.avatar_center_norm[0],
            avatar_y_norm=self.task.avatar_center_norm[1],
            anchor_norm=self.task.anchor_norm,
            radius_norm=self.task.radius_norm,
            tick_ms=self._waypoint_tick_ms,
            enable_wall_slide=True,
        )
        wp_ctrl = WaypointWalkController(
            scrcpy_client=self.scrcpy_client,
            waypoint=goal,
            joystick=self._joystick,
            motion_estimator=self._clone_motion_estimator(),
        )
        wp_ctrl.start_motion()
        try:
            sub_res = await run_subloop(
                wp_ctrl,
                tracer=tracer,
                parent_span_id=parent_span_id,
                cancel=cancel,
                max_steps=self._max_waypoint_ticks,
                timeout_seconds=goal.max_duration_s + 2.0,
                attributes={"controller": "waypoint_walk_controller", "goal": reason},
            )
        finally:
            wp_ctrl.stop_motion()

        dx_px, dy_px = wp_ctrl.displacement_xy_px
        self.memory.cumulative_dx_px += dx_px
        self.memory.cumulative_dy_px += dy_px

        meta: dict[str, Any] = {
            "traveled_px": round(wp_ctrl.total_traveled_px, 1),
            "dx_px": round(dx_px, 1),
            "dy_px": round(dy_px, 1),
            "wp_steps": sub_res.steps,
            "already_at_target": "already_at_waypoint" in (sub_res.summary or ""),
            "blocked_angle_deg": wp_ctrl.last_blocked_angle_deg,
            "popup": "interrupted_by_popup" in sub_res.reason,
        }
        # Once the avatar has meaningfully walked (camera tracks avatar back to screen center),
        # reset any off-center initial `avatar_center_norm` override back to (0.50, 0.50) so
        # subsequent steps do not keep computing compass vectors from a stale corner coordinate.
        if wp_ctrl.total_traveled_px >= 60.0 and self.task.avatar_center_norm != (0.50, 0.50):
            self.task.avatar_center_norm = (0.50, 0.50)
        return sub_res.status, sub_res.reason, meta

    def _record(
        self,
        step: int,
        dec: TacticalDecision,
        status: str,
        reason: str,
        sub_detail: str = "",
    ) -> None:
        self.memory.last_action_kind = dec.kind
        self.telemetry.append(
            TacticalStepTelemetry(
                step=step,
                policy=self.policy.name,
                decide_ms=dec.decide_ms,
                kind=dec.kind,
                confidence=dec.confidence,
                goal_completed_prob=dec.goal_completed_prob,
                target_visible_prob=dec.target_visible_prob,
                popup_blocking_prob=dec.popup_blocking_prob,
                status=status,
                reason=reason,
                sub_detail=sub_detail,
            )
        )

    async def step(
        self,
        step_index: int,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> SubLoopStepOutcome:
        cancel.raise_if_cancelled()
        self.memory.steps_taken = step_index

        frame = self.scrcpy_client.get_latest_frame(copy=True)
        if frame is None:
            await asyncio.sleep(0.08)
            return SubLoopStepOutcome(status="continue", action="wait_frame", reason="no_frame")

        # Capture clean initial frame once at task start (non-loading) for before/after delta checks
        if self.memory.start_frame_jpeg is None and not self._is_dark_loading_screen(frame.bgr):
            self.memory.start_frame_jpeg = encode_frame_jpeg(
                frame.bgr,
                resize_width=self.task.resize_width,
                jpeg_quality=self.task.jpeg_quality,
            )

        # Fast-path: if System Two supplied an explicit initial polyline in spatial/hybrid mode,
        # run it first on step 1 and then hand control straight into S1-A.
        # In pure `mode="ui"`, waypoints are never joystick walks (ignore accidental waypoints).
        if (
            step_index == 1
            and self.task.mode != "ui"
            and self.task.waypoints
            and not self._initial_waypoints_consumed
        ):
            self._initial_waypoints_consumed = True
            wp_status, wp_reason, wp_meta = await self._run_waypoint_leg(
                self.task.waypoints,
                reason=f"initial_polyline:{self.task.objective[:60]}",
                tracer=tracer,
                parent_span_id=parent_span_id,
                cancel=cancel,
            )
            net_leg_px = math.hypot(
                float(wp_meta.get("dx_px", 0.0)), float(wp_meta.get("dy_px", 0.0))
            )
            self.memory.last_step_moved = net_leg_px >= 10.0
            self.memory.record_action(
                f"initial_polyline({len(self.task.waypoints)}pts)->{wp_status}(net={net_leg_px:.0f}px)"
            )
            if wp_meta.get("popup"):
                self.memory.last_event_note = (
                    "Popup interrupted initial walk; dismiss the popup and continue the task."
                )
            elif wp_status == "escalated" and wp_meta.get("blocked_angle_deg") is not None:
                blk = self.memory.mark_blocked_angle(float(wp_meta["blocked_angle_deg"]))
                self.memory.consecutive_stalls += 1
                self.memory.last_event_note = (
                    f"Initial polyline blocked near {blk} (net={net_leg_px:.0f}px); route around it."
                )
            else:
                if net_leg_px >= 10.0 or wp_meta.get("already_at_target"):
                    self.memory.subactions_completed += 1
                    self.memory.consecutive_stalls = 0
                    if self.task.dwell_seconds > 0.0:
                        await asyncio.sleep(self.task.dwell_seconds)
                    self.memory.last_event_note = (
                        f"Initial polyline reached destination (net={net_leg_px:.0f}px"
                        + (f", dwelled {self.task.dwell_seconds:.1f}s" if self.task.dwell_seconds > 0 else "")
                        + "); compare start_screen vs screen to check if done."
                    )
                else:
                    self.memory.consecutive_stalls += 1
                    self.memory.last_event_note = (
                        f"Initial polyline barely moved (net={net_leg_px:.0f}px); adjust direction."
                    )
            return SubLoopStepOutcome(
                status="continue",
                action=f"initial_polyline({len(self.task.waypoints)}pts)",
                reason=f"{wp_status}:{wp_reason}",
                metadata=wp_meta,
            )

        # Wait out any black scene transition before asking S1-A
        if self._is_dark_loading_screen(frame.bgr):
            waited_ms = await self._wait_out_loading_screen()
            return SubLoopStepOutcome(
                status="continue",
                action="wait_loading",
                reason=f"waited_loading_{waited_ms}ms",
            )

        cur_hash = self._frame_hash(frame.bgr)
        mad_vs_prev = (
            self._frame_mad(self._last_frame_bgr, frame.bgr)
            if self._last_frame_bgr is not None
            else 0.0
        )
        frame_unchanged = bool(
            (self.memory.last_frame_hash and cur_hash == self.memory.last_frame_hash)
            or (self._last_frame_bgr is not None and mad_vs_prev < 4.5)
        )

        # Structural screen transition: a big MAD jump invalidates the delegated context
        # (reward cutscene, forced dialog, brand-new panel). Reset stall counters so S1-A
        # re-reads the screen instead of grinding on stale completion criteria.
        self.memory.last_screen_mad = mad_vs_prev
        if mad_vs_prev >= self.task.structural_change_mad:
            self.memory.structural_changes += 1
            self.memory.steps_since_structural_change = 0
            self.memory.consecutive_stalls = 0
            self.memory.consecutive_escalate_votes = 0
            # Refresh the local phase anchor frame on structural scene changes so `start_screen`
            # stays relevant to the current sub-screen instead of comparing against an old scene.
            self.memory.start_frame_jpeg = encode_frame_jpeg(
                frame.bgr,
                resize_width=self.task.resize_width,
                jpeg_quality=self.task.jpeg_quality,
            )
            # Only "unexpected" when the jump follows our own panel/tap action, not our walking.
            if self.memory.last_action_kind in (
                "tap",
                "dismiss_popup",
                "close_panel",
                "back",
                "scroll_down",
                "scroll_up",
            ):
                self.memory.unexpected_ui_transition = True
            self.memory.last_event_note = (
                f"Screen changed structurally (MAD={mad_vs_prev:.1f}); previous completion "
                "context may no longer apply — re-evaluate before continuing."
            )
        else:
            self.memory.steps_since_structural_change += 1

        self.memory.last_frame_hash = cur_hash
        self._last_frame_bgr = frame.bgr.copy()

        # 1. Ask S1-A TacticalPolicy for next tactical decision
        step_frame_ref = self._save_step_frame(frame.bgr)
        dec = await self.policy.decide(frame.bgr, self.task, self.memory)

        # 2. Task completed
        if dec.kind == "done":
            self._record(step_index, dec, "done", dec.reason)
            return SubLoopStepOutcome(
                status="done",
                action="done",
                reason=dec.reason,
                timings_ms={"decide_ms": dec.decide_ms},
                metadata=self._decision_trace_meta(
                    dec,
                    frame_ref=step_frame_ref,
                    extra={
                        "subactions_completed": self.memory.subactions_completed,
                        "popups_dismissed": self.memory.popups_dismissed,
                        "net_dx_px": round(self.memory.cumulative_dx_px, 1),
                        "net_dy_px": round(self.memory.cumulative_dy_px, 1),
                    },
                ),
            )

        # 3. Genuine impasse escalation (proactive gate: require either high confidence,
        #    consecutive escalate votes, or exhausted local stall retries)
        if dec.kind == "escalate":
            self.memory.consecutive_escalate_votes += 1
            should_escalate = (
                dec.confidence >= self.task.escalate_conf_threshold
                or self.memory.consecutive_escalate_votes >= 2
                or self.memory.consecutive_stalls >= self.task.max_consecutive_stalls
            )
            if should_escalate:
                self._record(step_index, dec, "escalate", dec.reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=dec.reason,
                    timings_ms={"decide_ms": dec.decide_ms},
                    metadata=self._decision_trace_meta(
                        dec,
                        frame_ref=step_frame_ref,
                        extra={
                            "subactions_completed": self.memory.subactions_completed,
                            "popups_dismissed": self.memory.popups_dismissed,
                            "stalls": self.memory.consecutive_stalls,
                        },
                    ),
                )
            # One cautious retry pause before giving up
            self.memory.last_event_note = f"Soft escalate ({dec.reason}); re-checking next frame."
            await asyncio.sleep(self.task.settle_delay_s)
            self._record(step_index, dec, "continue", "soft_escalate_recheck")
            return SubLoopStepOutcome(
                status="continue",
                action="recheck_before_escalate",
                reason=dec.reason,
                timings_ms={"decide_ms": dec.decide_ms},
                metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref),
            )

        # Reset escalate vote counter when S1-A produces an actionable step
        self.memory.consecutive_escalate_votes = 0

        # 4. Inline modal popup dismissal (never bounces back to System Two)
        if dec.kind == "dismiss_popup":
            if self.memory.popups_dismissed >= self.task.max_popup_dismissals:
                reason = f"popup_dismiss_cap_reached({self.memory.popups_dismissed})"
                self._record(step_index, dec, "escalate", reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    timings_ms={"decide_ms": dec.decide_ms},
                    metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref),
                )
            tx, ty = self._norm_to_px(*(dec.tap_norm or (0.50, 0.86)))
            await asyncio.to_thread(self.scrcpy_client.tap, tx, ty)
            self.memory.popups_dismissed += 1
            self.memory.record_action(f"dismiss_popup({tx},{ty})")
            await asyncio.sleep(self.task.settle_delay_s)
            loading_ms = await self._wait_out_loading_screen()
            post_frame = self.scrcpy_client.get_latest_frame(copy=True)
            popup_no_effect = (
                loading_ms == 0
                and post_frame is not None
                and self._frame_mad(frame.bgr, post_frame.bgr) < 4.5
            )
            if popup_no_effect:
                self.memory.consecutive_stalls += 1
                self.memory.last_event_note = (
                    f"Popup dismiss tap ({tx},{ty}) had no visual effect; try another close/X button or escalate."
                )
                if self.memory.consecutive_stalls >= 2:
                    reason = f"popup_dismiss_no_effect_at({tx},{ty})"
                    self._record(step_index, dec, "escalate", reason, f"tap({tx},{ty})")
                    return SubLoopStepOutcome(
                        status="escalate",
                        action="escalate",
                        reason=reason,
                        timings_ms={"decide_ms": dec.decide_ms, "loading_ms": loading_ms},
                        metadata=self._decision_trace_meta(
                            dec, frame_ref=step_frame_ref, extra={"tap_px": [tx, ty], "no_effect": True}
                        ),
                    )
            else:
                self.memory.consecutive_stalls = 0
                self.memory.last_event_note = "Dismissed routine popup; continue primary objective."
            self._record(step_index, dec, "continue", dec.reason, f"tap({tx},{ty})")
            return SubLoopStepOutcome(
                status="continue",
                action=f"dismiss_popup({tx},{ty})",
                reason=dec.reason,
                timings_ms={"decide_ms": dec.decide_ms},
                metadata=self._decision_trace_meta(
                    dec, frame_ref=step_frame_ref, extra={"tap_px": [tx, ty], "no_effect": popup_no_effect}
                ),
            )

        # 5. Spatial movement via S1-B (WaypointWalkController with polyline & wall-slide)
        if dec.kind == "walk_polyline" and dec.waypoints:
            wp_status, wp_reason, wp_meta = await self._run_waypoint_leg(
                dec.waypoints,
                reason=dec.reason or self.task.objective[:60],
                tracer=tracer,
                parent_span_id=parent_span_id,
                cancel=cancel,
            )
            traveled = float(wp_meta.get("traveled_px", 0.0))
            net_leg_px = math.hypot(
                float(wp_meta.get("dx_px", 0.0)), float(wp_meta.get("dy_px", 0.0))
            )
            intended_dir = str(dec.metadata.get("direction") or "")

            if wp_meta.get("popup"):
                # S1-B hit a reward/dialogue popup mid-walk -> hand right back to S1-A to dismiss & continue!
                self.memory.consecutive_stalls = 0
                self.memory.last_step_moved = net_leg_px >= 10.0
                self.memory.record_action(f"walk->popup(net={net_leg_px:.0f}px)")
                self.memory.last_event_note = (
                    "Popup appeared mid-walk; dismiss it and then check whether objective is complete."
                )
                self._record(step_index, dec, "continue", "walk_popup_inline", wp_reason)
                return SubLoopStepOutcome(
                    status="continue",
                    action="walk_interrupted_by_popup",
                    reason=wp_reason,
                    timings_ms={"decide_ms": dec.decide_ms},
                    metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref, extra=wp_meta),
                )

            if wp_status == "escalated":
                # Wall-slide reflex inside S1-B already failed -> block BOTH actual blocked angle AND intended sector
                blocked_tags: list[str] = []
                if wp_meta.get("blocked_angle_deg") is not None:
                    blocked_tags.append(
                        self.memory.mark_blocked_angle(float(wp_meta["blocked_angle_deg"]))
                    )
                if intended_dir and intended_dir not in blocked_tags:
                    blocked_tags.append(self.memory.mark_blocked_direction(intended_dir))
                blk_label = "+".join(blocked_tags) if blocked_tags else "unknown"

                self.memory.last_step_moved = False
                self.memory.consecutive_stalls += 1
                self.memory.record_action(f"walk_blocked({blk_label}, net={net_leg_px:.0f}px)")
                # If walking keeps yielding near-zero optical-flow displacement (e.g. dark low-texture
                # exploration grids where clicking a node works instead of joystick), advise switching to tap.
                if (
                    self.memory.consecutive_stalls >= 4
                    and len(self.memory.active_blocked_directions()) >= 3
                    and "tap_target" in self.task.allowed_actions()
                ):
                    self.memory.disable_action("walk_to_target", ttl_steps=4)
                    self.memory.disable_action("explore_direction", ttl_steps=4)
                    self.memory.last_event_note = (
                        "Joystick movement produced almost zero displacement across multiple directions "
                        "(low-texture map or click-to-move mode); tap target_box or guide_highlight directly."
                    )
                else:
                    self.memory.last_event_note = (
                        f"Direction {blk_label} is blocked by an obstacle (net={net_leg_px:.0f}px); "
                        f"choose a different open direction or doorway."
                    )
                if self.memory.consecutive_stalls >= self.task.max_consecutive_stalls:
                    reason = (
                        f"tactical_stalled_after_{self.memory.consecutive_stalls}_blocks"
                        f"(last={wp_reason})"
                    )
                    self._record(step_index, dec, "escalate", reason, wp_reason)
                    return SubLoopStepOutcome(
                        status="escalate",
                        action="escalate",
                        reason=reason,
                        timings_ms={"decide_ms": dec.decide_ms},
                        metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref, extra=wp_meta),
                    )
                self._record(step_index, dec, "continue", f"reroute_around_{blk_label}", wp_reason)
                return SubLoopStepOutcome(
                    status="continue",
                    action=f"reroute({blk_label})",
                    reason=wp_reason,
                    timings_ms={"decide_ms": dec.decide_ms},
                    metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref, extra=wp_meta),
                )

            # Successful walk leg: distinguish already-on-target arrival (dwell!) from genuine wall jitter
            already_at_target = bool(wp_meta.get("already_at_target"))
            moved_cleanly = net_leg_px >= 10.0 or (traveled >= 18.0 and not frame_unchanged)
            self.memory.last_step_moved = moved_cleanly or already_at_target
            if already_at_target:
                dwell_s = max(1.2, self.task.dwell_seconds)
                await asyncio.sleep(dwell_s)
                self.memory.consecutive_stalls = 0
                self.memory.unexpected_ui_transition = False
                self.memory.subactions_completed += 1
                self.memory.record_action(f"dwell_on_target({dec.waypoints[-1]}, {dwell_s:.1f}s)")
                self.memory.last_event_note = (
                    f"Avatar is already standing directly on target {dec.waypoints[-1]} and dwelled {dwell_s:.1f}s "
                    f"to trigger any floor pad/pickup/recruitment; check if objective is now complete."
                )
            elif moved_cleanly:
                self.memory.consecutive_stalls = 0
                self.memory.unexpected_ui_transition = False
                self.memory.subactions_completed += 1
                if self.task.dwell_seconds > 0.0 and dec.metadata.get("source") in ("target_box", "visible_box_override"):
                    await asyncio.sleep(self.task.dwell_seconds)
                self.memory.record_action(f"walk({dec.waypoints[-1]}, net={net_leg_px:.0f}px)")
                self.memory.last_event_note = (
                    f"Walked net={net_leg_px:.0f}px"
                    + (
                        f" and dwelled {self.task.dwell_seconds:.1f}s on pad"
                        if (self.task.dwell_seconds > 0.0 and dec.metadata.get("source") in ("target_box", "visible_box_override"))
                        else ""
                    )
                    + "; compare start_screen vs screen to verify if objective is done."
                )
            else:
                if intended_dir:
                    self.memory.mark_blocked_direction(intended_dir)
                self.memory.consecutive_stalls += 1
                self.memory.record_action(f"walk_no_progress({intended_dir or dec.waypoints[-1]}, net={net_leg_px:.0f}px)")
                self.memory.last_event_note = (
                    f"Walk produced almost no net movement (net={net_leg_px:.0f}px); try a different direction."
                )
                if self.memory.consecutive_stalls >= self.task.max_consecutive_stalls:
                    reason = f"tactical_stalled_no_net_motion(net={net_leg_px:.1f}px)"
                    self._record(step_index, dec, "escalate", reason, wp_reason)
                    return SubLoopStepOutcome(
                        status="escalate",
                        action="escalate",
                        reason=reason,
                        timings_ms={"decide_ms": dec.decide_ms},
                        metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref, extra=wp_meta),
                    )
            self._record(step_index, dec, "continue", dec.reason, wp_reason)
            return SubLoopStepOutcome(
                status="continue",
                action=f"walk_polyline({len(dec.waypoints)}pts)",
                reason=wp_reason,
                timings_ms={"decide_ms": dec.decide_ms},
                metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref, extra=wp_meta),
            )

        # 6. Discrete UI tap
        if dec.kind == "tap" and dec.tap_norm is not None:
            tx, ty = self._norm_to_px(*dec.tap_norm)
            same_region_tap = (
                self._last_tap_px is not None
                and abs(tx - self._last_tap_px[0]) <= 36
                and abs(ty - self._last_tap_px[1]) <= 36
            )
            self._last_tap_px = (tx, ty)
            await asyncio.to_thread(self.scrcpy_client.tap, tx, ty)
            self.memory.subactions_completed += 1
            self.memory.record_action(f"tap({tx},{ty})")
            await asyncio.sleep(self.task.settle_delay_s)
            loading_ms = await self._wait_out_loading_screen()
            # Compare post-tap frame against pre-tap frame to measure whether the tap actually had effect
            post_frame = self.scrcpy_client.get_latest_frame(copy=True)
            tap_no_effect = (
                loading_ms == 0
                and post_frame is not None
                and self._frame_mad(frame.bgr, post_frame.bgr) < 5.5
            )
            if tap_no_effect or (frame_unchanged and same_region_tap):
                self.memory.consecutive_stalls += 1
            else:
                self.memory.consecutive_stalls = 0
            disabled_tap = self.memory.record_action_outcome(
                "tap", had_effect=not tap_no_effect, limit=self.task.same_action_no_effect_limit
            )
            self.memory.last_event_note = (
                f"Tapped ({tx},{ty}); check if completion criteria are satisfied."
                if not tap_no_effect
                else (
                    f"Tap at ({tx},{ty}) had no visual effect repeatedly; tap tutorial highlight or escalate."
                    if disabled_tap
                    else f"Tap at ({tx},{ty}) had no visual effect; try another element or tutorial highlight."
                )
            )
            if self.memory.consecutive_stalls >= min(self.task.max_tap_no_effect, self.task.max_consecutive_stalls):
                # Only escalate on repeated taps if `max_tap_no_effect` is genuinely exceeded
                reason = f"ui_tap_no_effect_after_{self.memory.consecutive_stalls}_attempts"
                self._record(step_index, dec, "escalate", reason, f"tap({tx},{ty})")
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    timings_ms={"decide_ms": dec.decide_ms, "loading_ms": loading_ms},
                    metadata=self._decision_trace_meta(
                        dec, frame_ref=step_frame_ref, extra={"tap_px": [tx, ty], "no_effect": True}
                    ),
                )
            self._record(step_index, dec, "continue", dec.reason, f"tap({tx},{ty})")
            return SubLoopStepOutcome(
                status="continue",
                action=f"tap({tx},{ty})",
                reason=dec.reason,
                timings_ms={"decide_ms": dec.decide_ms, "loading_ms": loading_ms},
                metadata=self._decision_trace_meta(
                    dec, frame_ref=step_frame_ref, extra={"tap_px": [tx, ty], "no_effect": tap_no_effect}
                ),
            )

        # 7. Scroll list up/down (with fast per-action circuit breaker when screen isn't scrollable)
        if dec.kind in ("scroll_down", "scroll_up"):
            detail = await self._scroll(dec.kind)
            self.memory.record_action(detail)
            await asyncio.sleep(self.task.settle_delay_s)
            post_frame = self.scrcpy_client.get_latest_frame(copy=True)
            scroll_no_effect = (
                post_frame is not None and self._frame_mad(frame.bgr, post_frame.bgr) < 4.5
            )
            if scroll_no_effect or frame_unchanged:
                self.memory.consecutive_stalls += 1
            else:
                self.memory.consecutive_stalls = 0
            disabled_scroll = self.memory.record_action_outcome(
                dec.kind, had_effect=not scroll_no_effect, limit=self.task.same_action_no_effect_limit
            )
            if disabled_scroll:
                # Disable BOTH scroll directions when the current screen clearly has no scrollable list
                self.memory.disable_action("scroll_down", ttl_steps=8)
                self.memory.disable_action("scroll_up", ttl_steps=8)
                self.memory.last_event_note = (
                    "Scrolling produced no visual change (screen is not a scrollable list); "
                    "try tapping a visible button, dragging, or escalate."
                )
                self._record(step_index, dec, "continue", f"{dec.kind}_disabled_no_effect", detail)
                return SubLoopStepOutcome(
                    status="continue",
                    action=detail,
                    reason=f"{dec.kind}_disabled_no_effect",
                    timings_ms={"decide_ms": dec.decide_ms},
                    metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref, extra={"no_effect": True}),
                )
            if self.memory.consecutive_stalls >= self.task.max_consecutive_stalls:
                reason = f"scroll_stalled_after_{self.memory.consecutive_stalls}_attempts"
                self._record(step_index, dec, "escalate", reason, detail)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    timings_ms={"decide_ms": dec.decide_ms},
                    metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref),
                )
            self._record(step_index, dec, "continue", dec.reason, detail)
            return SubLoopStepOutcome(
                status="continue",
                action=detail,
                reason=dec.reason,
                timings_ms={"decide_ms": dec.decide_ms},
                metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref),
            )

        # 7a. Screen drag / camera pan (any compass direction)
        if dec.kind == "drag":
            drag_dir = str(dec.metadata.get("drag_direction") or "move_E")
            detail = await self._drag_viewport(drag_dir)
            self.memory.record_action(detail)
            await asyncio.sleep(self.task.settle_delay_s)
            post_frame = self.scrcpy_client.get_latest_frame(copy=True)
            no_effect = post_frame is not None and self._frame_mad(frame.bgr, post_frame.bgr) < 4.0
            if no_effect:
                self.memory.consecutive_stalls += 1
                self.memory.last_event_note = f"{detail} produced minimal screen shift; try another drag direction."
            else:
                self.memory.consecutive_stalls = 0
                self.memory.last_event_note = f"Dragged viewport ({detail}); inspect updated screen."
            self.memory.record_action_outcome(
                "drag", had_effect=not no_effect, limit=self.task.same_action_no_effect_limit
            )
            if self.memory.consecutive_stalls >= self.task.max_consecutive_stalls:
                reason = f"drag_stalled_after_{self.memory.consecutive_stalls}_attempts"
                self._record(step_index, dec, "escalate", reason, detail)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    timings_ms={"decide_ms": dec.decide_ms},
                    metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref),
                )
            self._record(step_index, dec, "continue", dec.reason, detail)
            return SubLoopStepOutcome(
                status="continue",
                action=detail,
                reason=dec.reason,
                timings_ms={"decide_ms": dec.decide_ms},
                metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref, extra={"no_effect": no_effect}),
            )

        # 7b. Safe recovery primitives: close the active panel or send system BACK.
        #     Includes foreground-package guard so BACK can never exit the target game to launcher/camera.
        if dec.kind in ("close_panel", "back"):
            if self.memory.recovery_actions >= self.task.max_recovery_actions:
                reason = f"recovery_action_cap_reached({self.memory.recovery_actions})"
                self._record(step_index, dec, "escalate", reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    timings_ms={"decide_ms": dec.decide_ms},
                    metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref),
                )

            if dec.kind == "back":
                if self.memory.back_actions >= self.task.max_back_actions:
                    reason = f"back_action_cap_reached({self.memory.back_actions})"
                    self._record(step_index, dec, "escalate", reason)
                    return SubLoopStepOutcome(
                        status="escalate",
                        action="escalate",
                        reason=reason,
                        timings_ms={"decide_ms": dec.decide_ms},
                        metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref),
                    )
                self.memory.back_actions += 1
                await asyncio.to_thread(self.scrcpy_client.press_back)
                detail = "back_key"
                # Foreground package guard: if BACK backed out of the game, escalate immediately to S2
                if self.task.app_package_name and hasattr(self.scrcpy_client, "get_foreground_package"):
                    await asyncio.sleep(0.35)
                    fg_pkg = await asyncio.to_thread(self.scrcpy_client.get_foreground_package)
                    if fg_pkg and fg_pkg != self.task.app_package_name:
                        reason = f"left_target_app_after_back(fg={fg_pkg})"
                        self._record(step_index, dec, "escalate", reason, detail)
                        return SubLoopStepOutcome(
                            status="escalate",
                            action="escalate",
                            reason=reason,
                            timings_ms={"decide_ms": dec.decide_ms},
                            metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref, extra={"fg": fg_pkg}),
                        )
            else:
                tx, ty = self._norm_to_px(*(dec.tap_norm or (0.90, 0.12)))
                await asyncio.to_thread(self.scrcpy_client.tap, tx, ty)
                detail = f"close_panel({tx},{ty})"

            self.memory.recovery_actions += 1
            self.memory.record_action(detail)
            await asyncio.sleep(self.task.settle_delay_s)
            loading_ms = await self._wait_out_loading_screen()

            post_frame = self.scrcpy_client.get_latest_frame(copy=True)
            no_effect = (
                loading_ms == 0
                and post_frame is not None
                and self._frame_mad(frame.bgr, post_frame.bgr) < 5.5
            )
            if no_effect:
                self.memory.consecutive_stalls += 1
                self.memory.last_event_note = (
                    f"{detail} had no visual effect; try a different close target or escalate."
                )
            else:
                self.memory.consecutive_stalls = 0
                self.memory.last_event_note = (
                    f"{detail} changed the screen; re-read it and continue the objective."
                )

            self._record(step_index, dec, "continue", dec.reason, detail)
            return SubLoopStepOutcome(
                status="continue",
                action=detail,
                reason=dec.reason,
                timings_ms={"decide_ms": dec.decide_ms, "loading_ms": loading_ms},
                metadata=self._decision_trace_meta(
                    dec,
                    frame_ref=step_frame_ref,
                    extra={"no_effect": no_effect, "recovery_actions": self.memory.recovery_actions},
                ),
            )

        # 8. Brief wait
        await asyncio.sleep(max(0.5, self.task.settle_delay_s))
        self.memory.record_action("wait")
        self._record(step_index, dec, "continue", dec.reason or "wait")
        return SubLoopStepOutcome(
            status="continue",
            action="wait",
            reason=dec.reason or "waiting",
            timings_ms={"decide_ms": dec.decide_ms},
            metadata=self._decision_trace_meta(dec, frame_ref=step_frame_ref),
        )
