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
    TacticalTaskSpec,
    VisualSensor,
    _direction_to_screen_point,
    _nearest_compass_direction,
    encode_frame_jpeg,
    format_completion_criteria,
)
from domains.game.controller.waypoint_controller import WaypointGoal, WaypointWalkController
from domains.game.env.joystick_driver import JoystickDriver
from domains.game.env.scrcpy_client import ScrcpyClient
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
    Code-Driven System One Skill Controller (with on-demand `VisualSensor`).

    Control flow and exit conditions are owned 100% by deterministic Python skill loops;
    the lightweight visual model (`VisualSensor`, e.g. Jev) is called strictly as a narrow
    sensor (`locate_box`, `check_popup`, `check_condition`, `pick_open_direction`) instead of
    deciding arbitrary control-flow actions.

    Four deterministic skill loops:
      1. `walk_to_target`:
         - Traverse optional S2 `waypoints` first (doorway/corridor guide).
         - Visual-servo lock onto `locate_box(target)` via 25 Hz `WaypointWalkController`.
         - Inline modal popup dismissal (`check_popup`) when interrupted mid-walk.
         - 2-Strike obstacle detour rule: allow at most `max_obstacle_strikes` (2) local reroutes;
           also detect click-to-move dark maps (near-zero flow with visible `target_box`) and escalate fast.
         - Dual arrival gate: requires real physical movement / proximity + visual feedback check.
      2. `clear_popups`:
         - Loop `check_popup()` -> tap `close_center_norm` (or lower-continue fallback) until clear.
      3. `scroll_and_tap`:
         - Check `locate_box(target)` -> tap if visible -> otherwise scroll list; stop fast if static.
      4. `wait_and_collect`:
         - Poll `check_condition(criteria)` / `check_popup()` at steady intervals for animations & combat.
    """

    name = "tactical_controller"

    def __init__(
        self,
        *,
        scrcpy_client: ScrcpyClient,
        policy: VisualSensor,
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

        self._skill = task.resolved_skill()
        self._criteria_text = format_completion_criteria(
            task.completion_criteria, task.completion_checks, task.completion_mode
        )
        self._initial_waypoints_consumed = False
        self._last_frame_bgr: np.ndarray | None = None
        self._last_box_center: tuple[float, float] | None = None
        self._clean_popup_streak: int = 0
        self._scroll_no_effect_streak: int = 0
        self._tapped_target_in_scroll: bool = False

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
        sa = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        sb = cv2.resize(b, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
        return float(np.mean(np.abs(sa - sb)))

    @staticmethod
    def _is_dark_loading_screen(bgr: np.ndarray) -> bool:
        h, _ = bgr.shape[:2]
        top = bgr[: int(h * 0.25), :]
        bot = bgr[int(h * 0.75) :, :]
        return float(0.5 * (top.mean() + bot.mean())) < 14.0 and float(bgr.mean()) < 26.0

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
        if wp_ctrl.total_traveled_px >= 60.0 and self.task.avatar_center_norm != (0.50, 0.50):
            self.task.avatar_center_norm = (0.50, 0.50)
        return sub_res.status, sub_res.reason, meta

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

    def _record_step(
        self,
        step: int,
        *,
        kind: str,
        decide_ms: int,
        status: str,
        reason: str,
        confidence: float = 0.0,
        goal_completed_prob: float = 0.0,
        target_visible_prob: float = 0.0,
        popup_blocking_prob: float = 0.0,
        sub_detail: str = "",
    ) -> None:
        self.telemetry.append(
            TacticalStepTelemetry(
                step=step,
                policy=self.policy.name,
                decide_ms=decide_ms,
                kind=kind,
                confidence=confidence,
                goal_completed_prob=goal_completed_prob,
                target_visible_prob=target_visible_prob,
                popup_blocking_prob=popup_blocking_prob,
                status=status,
                reason=reason,
                sub_detail=sub_detail,
            )
        )

    @staticmethod
    def _box_dict(
        box_norm: tuple[float, float, float, float] | None,
        confidence: float,
    ) -> dict[str, float] | None:
        if box_norm is None:
            return None
        return {
            "left": round(float(box_norm[0]), 4),
            "top": round(float(box_norm[1]), 4),
            "right": round(float(box_norm[2]), 4),
            "bottom": round(float(box_norm[3]), 4),
            "confidence": round(float(confidence), 3),
        }

    def _build_jev_meta(
        self,
        *,
        action: str,
        action_confidence: float = 0.0,
        loc: Any | None = None,
        pop: Any | None = None,
        cond: Any | None = None,
        dir_read: Any | None = None,
    ) -> dict[str, Any]:
        target_box = self._box_dict(loc.box_norm, loc.confidence) if loc is not None else None
        popup_box = (
            self._box_dict(getattr(pop, "close_box_norm", None), pop.close_confidence)
            if pop is not None
            else None
        )
        return {
            "input": {
                "skill": self._skill,
                "has_start_image": self.memory.start_frame_jpeg is not None,
                "has_compass_image": dir_read is not None,
                "tactical_state": self.memory.to_policy_dict(),
            },
            "output": {
                "action": action,
                "action_confidence": round(float(action_confidence), 3),
                "action_probabilities": {},
                "goal_completed_prob": round(float(cond.prob), 3) if cond is not None else 0.0,
                "target_visible_prob": round(float(loc.visible_prob), 3) if loc is not None else 0.0,
                "popup_blocking_prob": round(float(pop.blocking_prob), 3) if pop is not None else 0.0,
                "target_box": target_box,
                "popup_close_box": popup_box,
                "explore_direction": getattr(dir_read, "direction", None),
                "explore_direction_probabilities": (
                    {str(k): round(float(v), 3) for k, v in (dir_read.probabilities or {}).items()}
                    if dir_read is not None
                    else {}
                ),
            },
        }

    async def _dismiss_popup_if_present(
        self,
        frame_bgr: np.ndarray,
        *,
        step_index: int,
        frame_ref: str | None,
    ) -> SubLoopStepOutcome | None:
        """Sensor check for blocking modal popup; taps close box if present and returns continue outcome."""
        if not self.task.auto_dismiss_popups:
            return None
        pop = await self.policy.check_popup(
            frame_bgr,
            popup_examples_hint=self.task.popup_examples_hint,
            popup_close_hint=self.task.popup_close_hint,
        )
        if not pop.blocking and pop.blocking_prob < self.task.popup_prob_threshold:
            return None
        if self.memory.popups_dismissed >= self.task.max_popup_dismissals:
            reason = f"popup_dismiss_cap_reached({self.memory.popups_dismissed})"
            self._record_step(
                step_index,
                kind="escalate",
                decide_ms=pop.decide_ms,
                status="escalate",
                reason=reason,
                popup_blocking_prob=pop.blocking_prob,
            )
            return SubLoopStepOutcome(
                status="escalate",
                action="escalate",
                reason=reason,
                timings_ms={"decide_ms": pop.decide_ms},
                metadata={"frame_ref": frame_ref, "skill": self._skill},
            )

        tap_norm = (
            pop.close_center_norm
            if (pop.close_center_norm is not None and pop.close_confidence >= self.task.min_box_confidence)
            else (0.50, 0.86)
        )
        tx, ty = self._norm_to_px(*tap_norm)
        await asyncio.to_thread(self.scrcpy_client.tap, tx, ty)
        self.memory.popups_dismissed += 1
        self.memory.record_action(f"dismiss_popup({tx},{ty})")
        await asyncio.sleep(self.task.settle_delay_s)
        await self._wait_out_loading_screen()
        self._record_step(
            step_index,
            kind="dismiss_popup",
            decide_ms=pop.decide_ms,
            status="continue",
            reason=f"popup_dismissed(prob={pop.blocking_prob:.2f})",
            popup_blocking_prob=pop.blocking_prob,
            sub_detail=f"tap({tx},{ty})",
        )
        return SubLoopStepOutcome(
            status="continue",
            action=f"dismiss_popup({tx},{ty})",
            reason=f"popup_prob={pop.blocking_prob:.2f}",
            timings_ms={"decide_ms": pop.decide_ms},
            metadata={
                "frame_ref": frame_ref,
                "tap_px": [tx, ty],
                "skill": self._skill,
                "jev": self._build_jev_meta(
                    action="dismiss_popup",
                    action_confidence=pop.close_confidence or pop.blocking_prob,
                    pop=pop,
                ),
                "decision": {
                    "kind": "dismiss_popup",
                    "tap_norm": [round(float(tap_norm[0]), 4), round(float(tap_norm[1]), 4)],
                },
            },
        )

    # ------------------------------------------------------------------ #
    # Skill 1: `walk_to_target` (polyline + visual servo + 2-strike + dual arrival gate)
    # ------------------------------------------------------------------ #
    async def _step_walk(
        self,
        step_index: int,
        frame_bgr: np.ndarray,
        frame_ref: str | None,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> SubLoopStepOutcome:
        # 1a. Traverse S2-supplied initial waypoints first (only once)
        if self.task.waypoints and not self._initial_waypoints_consumed:
            self._initial_waypoints_consumed = True
            wp_status, wp_reason, wp_meta = await self._run_waypoint_leg(
                self.task.waypoints,
                reason=f"polyline:{self.task.objective[:48]}",
                tracer=tracer,
                parent_span_id=parent_span_id,
                cancel=cancel,
            )
            net_leg_px = math.hypot(float(wp_meta.get("dx_px", 0.0)), float(wp_meta.get("dy_px", 0.0)))
            if wp_meta.get("popup"):
                return SubLoopStepOutcome(
                    status="continue",
                    action="walk_interrupted_by_popup",
                    reason=wp_reason,
                    metadata=wp_meta,
                )
            if wp_status == "escalated":
                # Keep initial S2 polyline separate from S1's 2-strike budget: S2 open-loop waypoints
                # can clip a corner or suffer camera snapback without meaning S1 visual-servo failed.
                if wp_meta.get("blocked_angle_deg") is not None:
                    self.memory.mark_blocked_angle(float(wp_meta["blocked_angle_deg"]))
                self.memory.last_event_note = (
                    f"Initial polyline hit obstacle ({wp_reason}); camera may have snapped back to avatar—use visual servo."
                )
            elif net_leg_px >= 10.0 or wp_meta.get("already_at_target"):
                self.memory.subactions_completed += 1
                self.memory.obstacle_strikes = 0
                if self.task.dwell_seconds > 0.0:
                    await asyncio.sleep(self.task.dwell_seconds)
            self._record_step(
                step_index,
                kind="walk_polyline",
                decide_ms=0,
                status="continue",
                reason=f"initial_polyline:{wp_status}",
                sub_detail=wp_reason,
            )
            return SubLoopStepOutcome(
                status="continue",
                action=f"initial_polyline({len(self.task.waypoints)}pts)",
                reason=f"{wp_status}:{wp_reason}",
                metadata=wp_meta,
            )

        # 1b. Check for inline modal popup first (especially right after a walk or pickup)
        pop_outcome = await self._dismiss_popup_if_present(
            frame_bgr, step_index=step_index, frame_ref=frame_ref
        )
        if pop_outcome is not None:
            return pop_outcome

        # 1c. Ask VisualSensor where the target box is right now
        loc = await self.policy.locate_box(
            frame_bgr,
            self.task.target_description,
            hint=self.task.hint,
            objective=self.task.objective,
        )

        # Safety gate for real-money / paid gacha targets
        if not self.task.allow_risky_targets and loc.risky_prob >= 0.72:
            reason = f"risky_target_blocked(risk={loc.risky_prob:.2f})"
            self._record_step(step_index, kind="escalate", decide_ms=loc.decide_ms, status="escalate", reason=reason)
            return SubLoopStepOutcome(status="escalate", action="escalate", reason=reason)

        # World-space HUD guard for walk_to_target:
        # HUD strips (top resource bar y < 0.14, bottom buttons/quest banner y > 0.80,
        # far-left/right icon rails x < 0.08 or x > 0.86) are UI overlays, NEVER walkable
        # world-floor targets. Filtering them prevents walking into fences or falsely
        # triggering `click_to_move_suspected` on a glowing quest-banner tutorial ring.
        in_playfield = (
            loc.center_norm is not None
            and 0.08 <= loc.center_norm[0] <= 0.86
            and 0.14 <= loc.center_norm[1] <= 0.80
        )
        box_valid = (
            loc.center_norm is not None
            and loc.confidence >= self.task.min_box_confidence
            and in_playfield
        )

        # 1d. Dual Arrival Gate:
        #     Physical gate (real displacement or target right under avatar) + Visual gate (check_condition)
        w = max(320, self.scrcpy_client.screen_width or 496)
        h = max(480, self.scrcpy_client.screen_height or 1080)
        box_dist_px: float | None = None
        if box_valid and loc.center_norm is not None:
            box_dist_px = math.hypot(
                (loc.center_norm[0] - self.task.avatar_center_norm[0]) * w,
                (loc.center_norm[1] - self.task.avatar_center_norm[1]) * h,
            )

        net_total_px = math.hypot(self.memory.cumulative_dx_px, self.memory.cumulative_dy_px)
        near_threshold_px = 42.0 * (w / 496.0)
        if box_dist_px is not None:
            self.memory.last_target_dist_px = box_dist_px
            if self.memory.min_target_dist_px is None or box_dist_px < self.memory.min_target_dist_px:
                self.memory.min_target_dist_px = box_dist_px
            # Mark that the player actually got close to a visible target (e.g. about to pick up coins)
            if box_dist_px <= 110.0 * (w / 496.0):
                self.memory.ever_saw_target_near = True

        # Only treat `not loc.visible` as "target disappeared because we picked it up / consumed it"
        # when we actually approached close to it earlier (`ever_saw_target_near`). Never exit early
        # on an off-screen search target that has not yet entered view!
        picked_up_and_gone = (
            self.memory.ever_saw_target_near
            and self.memory.subactions_completed >= 1
            and not loc.visible
            and net_total_px >= 15.0
        )
        physical_ready = (
            (box_dist_px is not None and box_dist_px <= near_threshold_px)
            or picked_up_and_gone
        )
        if physical_ready:
            if box_dist_px is not None and box_dist_px <= near_threshold_px and self.task.dwell_seconds > 0.0:
                await asyncio.sleep(self.task.dwell_seconds)
            cond = await self.policy.check_condition(
                frame_bgr,
                self._criteria_text,
                start_jpeg=self.memory.start_frame_jpeg,
                tactical_state=self.memory.to_policy_dict(),
            )
            if cond.satisfied or (picked_up_and_gone and net_total_px >= 25.0):
                reason = (
                    f"dual_gate_arrived(dist_px={box_dist_px if box_dist_px is not None else -1:.1f}, "
                    f"net_px={net_total_px:.1f}, cond_prob={cond.prob:.2f}, near_pickup={picked_up_and_gone})"
                )
                self._record_step(
                    step_index,
                    kind="done",
                    decide_ms=loc.decide_ms + cond.decide_ms,
                    status="done",
                    reason=reason,
                    goal_completed_prob=cond.prob,
                    target_visible_prob=loc.visible_prob,
                )
                return SubLoopStepOutcome(
                    status="done",
                    action="done",
                    reason=reason,
                    timings_ms={"decide_ms": loc.decide_ms + cond.decide_ms},
                    metadata={
                        "frame_ref": frame_ref,
                        "net_px": round(net_total_px, 1),
                        "jev": self._build_jev_meta(
                            action="done",
                            action_confidence=cond.prob,
                            loc=loc,
                            cond=cond,
                        ),
                    },
                )

        # 1e. Decide next waypoint: either visual-servo straight to visible box, OR pick open direction (bounded by 2-strike)
        blocked_set = set(self.memory.active_blocked_directions())
        waypoints: list[tuple[float, float]] | None = None
        intended_dir = ""
        source = ""
        dir_read: Any | None = None

        if box_valid and loc.center_norm is not None:
            cx = max(0.06, min(0.94, loc.center_norm[0]))
            cy = max(0.08, min(0.92, loc.center_norm[1]))
            box_dir = _nearest_compass_direction(
                cx - self.task.avatar_center_norm[0],
                cy - self.task.avatar_center_norm[1],
            )
            if box_dir not in blocked_set:
                waypoints = [(cx, cy)]
                intended_dir = box_dir
                source = "visual_servo_box"

        if waypoints is None:
            # 2-Strike Rule: if we already hit 2 obstacles without clearing, escalate fast to S2!
            if self.memory.obstacle_strikes >= self.task.max_obstacle_strikes:
                reason = f"two_strike_obstacle_limit(strikes={self.memory.obstacle_strikes}, blocked={list(blocked_set)})"
                self._record_step(step_index, kind="escalate", decide_ms=loc.decide_ms, status="escalate", reason=reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    timings_ms={"decide_ms": loc.decide_ms},
                    metadata={
                        "frame_ref": frame_ref,
                        "blocked": list(blocked_set),
                        "jev": self._build_jev_meta(action="escalate", loc=loc),
                    },
                )
            dir_read = await self.policy.pick_open_direction(
                frame_bgr,
                objective=self.task.objective,
                avatar_norm=self.task.avatar_center_norm,
                blocked_directions=list(blocked_set),
                hint=self.task.hint,
            )
            if dir_read.direction is None:
                reason = f"no_open_direction(blocked={list(blocked_set)})"
                self._record_step(step_index, kind="escalate", decide_ms=loc.decide_ms + dir_read.decide_ms, status="escalate", reason=reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    timings_ms={"decide_ms": loc.decide_ms + dir_read.decide_ms},
                    metadata={
                        "frame_ref": frame_ref,
                        "blocked": list(blocked_set),
                        "jev": self._build_jev_meta(action="escalate", loc=loc, dir_read=dir_read),
                    },
                )
            intended_dir = dir_read.direction
            waypoints = [
                _direction_to_screen_point(
                    intended_dir,
                    avatar_norm=self.task.avatar_center_norm,
                    step_norm=self.task.explore_step_norm,
                )
            ]
            source = "open_direction_probe"

        jev_meta = self._build_jev_meta(
            action=source,
            action_confidence=(dir_read.confidence if dir_read is not None else loc.confidence),
            loc=loc,
            dir_read=dir_read,
        )

        # Execute leg via 25 Hz WaypointWalkController
        wp_status, wp_reason, wp_meta = await self._run_waypoint_leg(
            waypoints,
            reason=f"{source}:{self.task.objective[:40]}",
            tracer=tracer,
            parent_span_id=parent_span_id,
            cancel=cancel,
        )
        net_leg_px = math.hypot(float(wp_meta.get("dx_px", 0.0)), float(wp_meta.get("dy_px", 0.0)))

        if wp_meta.get("popup"):
            self.memory.subactions_completed += 1
            self._record_step(step_index, kind="walk_polyline", decide_ms=loc.decide_ms, status="continue", reason="walk_popup_interrupt")
            return SubLoopStepOutcome(
                status="continue",
                action="walk_interrupted_by_popup",
                reason=wp_reason,
                metadata={"frame_ref": frame_ref, "jev": jev_meta, **wp_meta},
            )

        if wp_status == "escalated" or net_leg_px < 8.0:
            # Only count a real strike when the leg failed to make meaningful progress (< 35px);
            # a leg that already covered 50+ px before touching an edge still counts as forward progress.
            if net_leg_px < 35.0:
                self.memory.obstacle_strikes += 1
                self.memory.no_progress_walk_legs += 1
            else:
                self.memory.obstacle_strikes = 0
                self.memory.no_progress_walk_legs = 0
                self.memory.subactions_completed += 1
            if wp_meta.get("blocked_angle_deg") is not None:
                self.memory.mark_blocked_angle(float(wp_meta["blocked_angle_deg"]))
            if intended_dir:
                self.memory.mark_blocked_direction(intended_dir)

            # Detect click-to-move / low-texture exploration screen (e.g. dark flashlight grid):
            # ONLY trigger when joystick movement has NEVER produced meaningful displacement so far
            # (`subactions_completed == 0` and `net_total_px < 25px`). Once the character has already
            # walked via joystick, the map is proven joystick-driven and must NOT misclassify a corner
            # snag as click-to-move.
            if (
                self.memory.no_progress_walk_legs >= 2
                and box_valid
                and self.memory.subactions_completed == 0
                and net_total_px < 25.0
            ):
                reason = (
                    f"click_to_move_suspected(no_motion_legs={self.memory.no_progress_walk_legs}, "
                    f"visible_box={loc.center_norm})"
                )
                self._record_step(step_index, kind="escalate", decide_ms=loc.decide_ms, status="escalate", reason=reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    metadata={"frame_ref": frame_ref, "suggested_tap_norm": loc.center_norm, "jev": jev_meta},
                )
            if self.memory.obstacle_strikes >= self.task.max_obstacle_strikes:
                reason = f"two_strike_obstacle_limit(strikes={self.memory.obstacle_strikes}, last={wp_reason})"
                self._record_step(step_index, kind="escalate", decide_ms=loc.decide_ms, status="escalate", reason=reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    metadata={"frame_ref": frame_ref, "jev": jev_meta, **wp_meta},
                )
        else:
            self.memory.obstacle_strikes = 0
            self.memory.no_progress_walk_legs = 0
            self.memory.subactions_completed += 1
            if wp_meta.get("already_at_target") and self.task.dwell_seconds > 0.0:
                await asyncio.sleep(self.task.dwell_seconds)

        self._record_step(
            step_index,
            kind="walk_polyline",
            decide_ms=loc.decide_ms,
            status="continue",
            reason=f"{source}({intended_dir}, net={net_leg_px:.0f}px)",
            confidence=loc.confidence,
            target_visible_prob=loc.visible_prob,
            sub_detail=wp_reason,
        )
        return SubLoopStepOutcome(
            status="continue",
            action=f"walk_polyline({len(waypoints)}pts)",
            reason=f"{source}:{wp_reason}",
            timings_ms={"decide_ms": loc.decide_ms + (dir_read.decide_ms if dir_read is not None else 0)},
            metadata={"frame_ref": frame_ref, "jev": jev_meta, **wp_meta},
        )

    # ------------------------------------------------------------------ #
    # Skill 2: `clear_popups` (code loop dismissing consecutive dialogs/rewards)
    # ------------------------------------------------------------------ #
    async def _step_clear_popups(
        self,
        step_index: int,
        frame_bgr: np.ndarray,
        frame_ref: str | None,
    ) -> SubLoopStepOutcome:
        pop = await self.policy.check_popup(
            frame_bgr,
            popup_examples_hint=self.task.popup_examples_hint,
            popup_close_hint=self.task.popup_close_hint,
        )
        if not pop.blocking and pop.blocking_prob < 0.55:
            # Screen is clear of popups -> verify completion or require 1 consecutive clean frame
            self._clean_popup_streak += 1
            if self._clean_popup_streak >= 1:
                reason = f"popups_cleared(dismissed={self.memory.popups_dismissed}, prob={pop.blocking_prob:.2f})"
                self._record_step(
                    step_index,
                    kind="done",
                    decide_ms=pop.decide_ms,
                    status="done",
                    reason=reason,
                    popup_blocking_prob=pop.blocking_prob,
                )
                return SubLoopStepOutcome(
                    status="done",
                    action="done",
                    reason=reason,
                    timings_ms={"decide_ms": pop.decide_ms},
                    metadata={
                        "frame_ref": frame_ref,
                        "jev": self._build_jev_meta(
                            action="done",
                            action_confidence=1.0 - pop.blocking_prob,
                            pop=pop,
                        ),
                    },
                )

        self._clean_popup_streak = 0
        if self.memory.popups_dismissed >= self.task.max_popup_dismissals:
            reason = f"popup_dismiss_cap_reached({self.memory.popups_dismissed})"
            self._record_step(step_index, kind="escalate", decide_ms=pop.decide_ms, status="escalate", reason=reason)
            return SubLoopStepOutcome(
                status="escalate",
                action="escalate",
                reason=reason,
                metadata={"frame_ref": frame_ref, "jev": self._build_jev_meta(action="escalate", pop=pop)},
            )

        tap_norm = (
            pop.close_center_norm
            if (pop.close_center_norm is not None and pop.close_confidence >= self.task.min_box_confidence)
            else (0.50, 0.86)
        )
        tx, ty = self._norm_to_px(*tap_norm)
        await asyncio.to_thread(self.scrcpy_client.tap, tx, ty)
        self.memory.popups_dismissed += 1
        self.memory.subactions_completed += 1
        await asyncio.sleep(self.task.settle_delay_s)
        await self._wait_out_loading_screen()

        post_frame = self.scrcpy_client.get_latest_frame(copy=True)
        no_effect = post_frame is not None and self._frame_mad(frame_bgr, post_frame.bgr) < 4.5
        if no_effect:
            self.memory.consecutive_stalls += 1
            if self.memory.consecutive_stalls >= 3:
                reason = f"popup_dismiss_stuck_at({tx},{ty})"
                self._record_step(step_index, kind="escalate", decide_ms=pop.decide_ms, status="escalate", reason=reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    metadata={
                        "frame_ref": frame_ref,
                        "tap_px": [tx, ty],
                        "jev": self._build_jev_meta(action="escalate", pop=pop),
                        "decision": {
                            "kind": "dismiss_popup",
                            "tap_norm": [round(float(tap_norm[0]), 4), round(float(tap_norm[1]), 4)],
                        },
                    },
                )
        else:
            self.memory.consecutive_stalls = 0

        self._record_step(
            step_index,
            kind="dismiss_popup",
            decide_ms=pop.decide_ms,
            status="continue",
            reason=f"dismissed(prob={pop.blocking_prob:.2f})",
            popup_blocking_prob=pop.blocking_prob,
            sub_detail=f"tap({tx},{ty})",
        )
        return SubLoopStepOutcome(
            status="continue",
            action=f"dismiss_popup({tx},{ty})",
            reason=f"popup_prob={pop.blocking_prob:.2f}",
            timings_ms={"decide_ms": pop.decide_ms},
            metadata={
                "frame_ref": frame_ref,
                "tap_px": [tx, ty],
                "jev": self._build_jev_meta(
                    action="dismiss_popup",
                    action_confidence=pop.close_confidence or pop.blocking_prob,
                    pop=pop,
                ),
                "decision": {
                    "kind": "dismiss_popup",
                    "tap_norm": [round(float(tap_norm[0]), 4), round(float(tap_norm[1]), 4)],
                },
            },
        )

    # ------------------------------------------------------------------ #
    # Skill 3: `scroll_and_tap` (scroll list until visible -> tap -> done)
    # ------------------------------------------------------------------ #
    async def _step_scroll_and_tap(
        self,
        step_index: int,
        frame_bgr: np.ndarray,
        frame_ref: str | None,
    ) -> SubLoopStepOutcome:
        if self._tapped_target_in_scroll:
            cond = await self.policy.check_condition(
                frame_bgr,
                self._criteria_text,
                start_jpeg=self.memory.start_frame_jpeg,
                tactical_state=self.memory.to_policy_dict(),
            )
            if cond.satisfied or self.memory.structural_changes >= 1:
                reason = f"scroll_and_tap_completed(cond={cond.prob:.2f})"
                self._record_step(step_index, kind="done", decide_ms=cond.decide_ms, status="done", reason=reason)
                return SubLoopStepOutcome(
                    status="done",
                    action="done",
                    reason=reason,
                    timings_ms={"decide_ms": cond.decide_ms},
                    metadata={"frame_ref": frame_ref, "jev": self._build_jev_meta(action="done", action_confidence=cond.prob, cond=cond)},
                )

        loc = await self.policy.locate_box(
            frame_bgr,
            self.task.target_description,
            hint=self.task.hint,
            objective=self.task.objective,
        )
        if not self.task.allow_risky_targets and loc.risky_prob >= 0.72:
            reason = f"risky_target_blocked(risk={loc.risky_prob:.2f})"
            self._record_step(step_index, kind="escalate", decide_ms=loc.decide_ms, status="escalate", reason=reason)
            return SubLoopStepOutcome(
                status="escalate",
                action="escalate",
                reason=reason,
                metadata={"frame_ref": frame_ref, "jev": self._build_jev_meta(action="escalate", loc=loc)},
            )

        if loc.visible and loc.center_norm is not None and loc.confidence >= self.task.min_box_confidence:
            tx, ty = self._norm_to_px(*loc.center_norm)
            await asyncio.to_thread(self.scrcpy_client.tap, tx, ty)
            self._tapped_target_in_scroll = True
            self.memory.subactions_completed += 1
            await asyncio.sleep(self.task.settle_delay_s)
            await self._wait_out_loading_screen()
            self._record_step(
                step_index,
                kind="tap",
                decide_ms=loc.decide_ms,
                status="continue",
                reason=f"tapped_found_item({tx},{ty})",
                target_visible_prob=loc.visible_prob,
            )
            return SubLoopStepOutcome(
                status="continue",
                action=f"tap({tx},{ty})",
                reason="found_and_tapped",
                timings_ms={"decide_ms": loc.decide_ms},
                metadata={
                    "frame_ref": frame_ref,
                    "tap_px": [tx, ty],
                    "jev": self._build_jev_meta(action="tap_target", action_confidence=loc.confidence, loc=loc),
                    "decision": {
                        "kind": "tap_target",
                        "tap_norm": [round(float(loc.center_norm[0]), 4), round(float(loc.center_norm[1]), 4)],
                    },
                },
            )

        if self.memory.scroll_attempts >= self.task.max_scroll_attempts:
            reason = f"scroll_item_not_found_after_{self.memory.scroll_attempts}_scrolls"
            self._record_step(step_index, kind="escalate", decide_ms=loc.decide_ms, status="escalate", reason=reason)
            return SubLoopStepOutcome(
                status="escalate",
                action="escalate",
                reason=reason,
                metadata={"frame_ref": frame_ref, "jev": self._build_jev_meta(action="escalate", loc=loc)},
            )

        detail = await self._scroll("scroll_down")
        self.memory.scroll_attempts += 1
        await asyncio.sleep(self.task.settle_delay_s)
        post_frame = self.scrcpy_client.get_latest_frame(copy=True)
        no_effect = post_frame is not None and self._frame_mad(frame_bgr, post_frame.bgr) < 4.5
        if no_effect:
            self._scroll_no_effect_streak += 1
            if self._scroll_no_effect_streak >= self.task.same_action_no_effect_limit:
                reason = "scroll_not_scrollable_stopped_fast"
                self._record_step(step_index, kind="escalate", decide_ms=loc.decide_ms, status="escalate", reason=reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    metadata={"frame_ref": frame_ref, "jev": self._build_jev_meta(action="escalate", loc=loc)},
                )
        else:
            self._scroll_no_effect_streak = 0

        self._record_step(step_index, kind="scroll_down", decide_ms=loc.decide_ms, status="continue", reason=detail)
        return SubLoopStepOutcome(
            status="continue",
            action=detail,
            reason="scrolling_to_find_target",
            timings_ms={"decide_ms": loc.decide_ms},
            metadata={
                "frame_ref": frame_ref,
                "jev": self._build_jev_meta(action="scroll_down", loc=loc),
            },
        )

    # ------------------------------------------------------------------ #
    # Skill 4: `wait_and_collect` (wait combat/animation -> claim victory popups -> done)
    # ------------------------------------------------------------------ #
    async def _step_wait_and_collect(
        self,
        step_index: int,
        frame_bgr: np.ndarray,
        frame_ref: str | None,
    ) -> SubLoopStepOutcome:
        cond = await self.policy.check_condition(
            frame_bgr,
            self._criteria_text,
            start_jpeg=self.memory.start_frame_jpeg,
            tactical_state=self.memory.to_policy_dict(),
        )
        # If we already dismissed at least one post-battle/victory popup AND the screen structurally
        # transitioned afterward, treat moderate condition confidence (>= 0.50) as done so multi-clause
        # criteria like "rewards collected AND back to overworld" don't spin until timeout.
        post_popup_relaxed = (
            self.memory.popups_dismissed >= 1
            and self.memory.structural_changes >= 1
            and cond.prob >= 0.50
        )
        if cond.satisfied or post_popup_relaxed:
            reason = (
                f"wait_condition_satisfied(prob={cond.prob:.2f}, popups={self.memory.popups_dismissed}, "
                f"relaxed={post_popup_relaxed})"
            )
            self._record_step(
                step_index,
                kind="done",
                decide_ms=cond.decide_ms,
                status="done",
                reason=reason,
                goal_completed_prob=cond.prob,
            )
            return SubLoopStepOutcome(
                status="done",
                action="done",
                reason=reason,
                timings_ms={"decide_ms": cond.decide_ms},
                metadata={
                    "frame_ref": frame_ref,
                    "jev": self._build_jev_meta(action="done", action_confidence=cond.prob, cond=cond),
                },
            )

        pop_outcome = await self._dismiss_popup_if_present(
            frame_bgr, step_index=step_index, frame_ref=frame_ref
        )
        if pop_outcome is not None:
            return pop_outcome

        # Also check if a post-popup screen settled cleanly for >= 3 polls without any new popup:
        # avoids waiting forever when `check_condition` hovers around 0.35-0.49 after returning to town.
        if self.memory.popups_dismissed >= 1 and self.memory.steps_since_structural_change >= 3:
            pop = await self.policy.check_popup(
                frame_bgr,
                popup_examples_hint=self.task.popup_examples_hint,
                popup_close_hint=self.task.popup_close_hint,
            )
            if not pop.blocking and pop.blocking_prob < 0.45:
                reason = (
                    f"wait_settled_after_popup(popups={self.memory.popups_dismissed}, "
                    f"cond_prob={cond.prob:.2f})"
                )
                self._record_step(
                    step_index,
                    kind="done",
                    decide_ms=cond.decide_ms + pop.decide_ms,
                    status="done",
                    reason=reason,
                    goal_completed_prob=cond.prob,
                )
                return SubLoopStepOutcome(
                    status="done",
                    action="done",
                    reason=reason,
                    timings_ms={"decide_ms": cond.decide_ms + pop.decide_ms},
                    metadata={
                        "frame_ref": frame_ref,
                        "jev": self._build_jev_meta(
                            action="done", action_confidence=cond.prob, pop=pop, cond=cond
                        ),
                    },
                )

        await asyncio.sleep(max(0.8, self.task.settle_delay_s))
        self._record_step(
            step_index,
            kind="wait",
            decide_ms=cond.decide_ms,
            status="continue",
            reason=f"waiting(cond_prob={cond.prob:.2f})",
            goal_completed_prob=cond.prob,
        )
        return SubLoopStepOutcome(
            status="continue",
            action="wait",
            reason=f"cond_prob={cond.prob:.2f}",
            timings_ms={"decide_ms": cond.decide_ms},
            metadata={
                "frame_ref": frame_ref,
                "jev": self._build_jev_meta(action="wait", action_confidence=cond.prob, cond=cond),
            },
        )

    # ------------------------------------------------------------------ #
    # Main SubLoop step dispatcher
    # ------------------------------------------------------------------ #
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

        if self.memory.start_frame_jpeg is None and not self._is_dark_loading_screen(frame.bgr):
            self.memory.start_frame_jpeg = encode_frame_jpeg(
                frame.bgr, resize_width=self.task.resize_width, jpeg_quality=self.task.jpeg_quality
            )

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
        self.memory.last_screen_mad = mad_vs_prev
        if mad_vs_prev >= self.task.structural_change_mad:
            self.memory.structural_changes += 1
            self.memory.steps_since_structural_change = 0
            self.memory.start_frame_jpeg = encode_frame_jpeg(
                frame.bgr, resize_width=self.task.resize_width, jpeg_quality=self.task.jpeg_quality
            )
        else:
            self.memory.steps_since_structural_change += 1

        self.memory.last_frame_hash = cur_hash
        self._last_frame_bgr = frame.bgr.copy()
        step_frame_ref = self._save_step_frame(frame.bgr)

        if self._skill == "walk_to_target":
            return await self._step_walk(
                step_index,
                frame.bgr,
                step_frame_ref,
                tracer=tracer,
                parent_span_id=parent_span_id,
                cancel=cancel,
            )
        if self._skill == "clear_popups":
            return await self._step_clear_popups(step_index, frame.bgr, step_frame_ref)
        if self._skill == "scroll_and_tap":
            return await self._step_scroll_and_tap(step_index, frame.bgr, step_frame_ref)
        return await self._step_wait_and_collect(step_index, frame.bgr, step_frame_ref)
