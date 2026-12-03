from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from typing import Any

import cv2

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import SubLoopExecutor, SubLoopStepOutcome
from domains.game.env.scrcpy_driver import JoystickDriver, ScrcpyClient
from domains.game.perception.motion import MotionStateEstimator


@dataclass
class WaypointGoal:
    """
    Screen-space visible waypoint goal issued by System Two.

    Because the top-down camera tracks the player near `avatar_norm` (default 0.50, 0.50),
    walking to a visible unobstructed point `(target_x_norm, target_y_norm)` on screen
    maps directly to a known 2D displacement vector `(-dx, -dy)` in background pixel motion.
    """

    target_x_norm: float
    target_y_norm: float
    reason: str = ""
    avatar_x_norm: float = 0.50
    avatar_y_norm: float = 0.50
    anchor_norm: tuple[float, float] = (0.50, 0.70)
    radius_norm: float = 0.14
    cruise_strength: float = 0.84
    slow_strength: float = 0.45
    slow_remaining_px: float = 55.0
    arrival_tolerance_px: float = 22.0
    # Calibration factor: camera follow displacement vs screen vector (1.0 = exact 1:1 camera lock)
    camera_follow_gain: float = 1.0
    tick_ms: int = 90
    max_duration_s: float = 8.0
    stuck_ticks_limit: int = 4
    # If optical flow drops out (low texture), cap by time estimate (~220 px/s at width=496)
    fallback_speed_px_per_s_at_496w: float = 210.0


class WaypointWalkController(SubLoopExecutor):
    """
    Visual-Odometry Straight-Line Waypoint Controller (System One).

    Solves the "wandering / blind bouncing" issue by executing a crisp, deterministic,
    zero-LLM-latency visual-odometry maneuver to a visible screen point `(tx, ty)`:
      1. Computes exact continuous heading angle and target pixel distance `D` from avatar center.
      2. Holds persistent virtual joystick smoothly along that heading (no 500 ms API blind gaps).
      3. Integrates true background displacement `(dx, dy)` via Lucas-Kanade optical flow at ~11 Hz,
         projecting progress along the intended unit vector until `traveled >= D - tolerance`.
      4. Automatically slows down within `slow_remaining_px` and brakes cleanly on arrival,
         immediate wall collision (~360 ms), or modal popup interrupt (<90 ms).
    """

    name = "waypoint_walk_controller"

    def __init__(
        self,
        *,
        scrcpy_client: ScrcpyClient,
        waypoint: WaypointGoal,
        joystick: JoystickDriver | None = None,
        motion_estimator: MotionStateEstimator | None = None,
    ) -> None:
        self.scrcpy_client = scrcpy_client
        self.waypoint = waypoint
        self.joystick = joystick or JoystickDriver(
            scrcpy_client,
            anchor_norm=waypoint.anchor_norm,
            radius_norm=waypoint.radius_norm,
            motor_hz=25.0,
            safety_idle_release_ms=1500,
        )
        self.motion_estimator = motion_estimator or MotionStateEstimator(
            min_displacement_px=1.6,
            stuck_threshold=waypoint.stuck_ticks_limit,
        )
        self._owns_joystick = joystick is None
        self._initialized = False
        self._start_ts = 0.0
        self._angle_deg = 0.0
        self._target_dist_px = 0.0
        self._unit_bg_x = 0.0  # expected background motion unit vector (opposite of avatar motion)
        self._unit_bg_y = 0.0
        self._traveled_px = 0.0
        self._lateral_drift_px = 0.0
        self._stuck_ticks = 0
        self._total_ticks = 0
        self._max_time_s = waypoint.max_duration_s
        self.telemetry: list[dict[str, Any]] = []

    def _init_geometry(self) -> None:
        w = max(320, self.scrcpy_client.screen_width or 496)
        h = max(480, self.scrcpy_client.screen_height or 1080)
        dx_px = (self.waypoint.target_x_norm - self.waypoint.avatar_x_norm) * w
        dy_px = (self.waypoint.target_y_norm - self.waypoint.avatar_y_norm) * h
        raw_dist = math.hypot(dx_px, dy_px)
        self._target_dist_px = raw_dist * self.waypoint.camera_follow_gain

        if raw_dist > 1e-3:
            # Compass heading: 0=N (dy<0), 90=E (dx>0), 180=S (dy>0), 270=W (dx<0)
            self._angle_deg = math.degrees(math.atan2(dx_px, -dy_px)) % 360.0
            # When avatar moves along (+dx, +dy), background shifts along (-dx, -dy)
            self._unit_bg_x = -dx_px / raw_dist
            self._unit_bg_y = -dy_px / raw_dist
        else:
            self._angle_deg = 0.0
            self._unit_bg_x = 0.0
            self._unit_bg_y = 0.0

        # Scale physical tolerance & speed bound to stream width (ref=496px)
        scale = w / 496.0
        self._tol_px = self.waypoint.arrival_tolerance_px * scale
        self._slow_px = self.waypoint.slow_remaining_px * scale
        est_speed = max(80.0, self.waypoint.fallback_speed_px_per_s_at_496w * scale)
        # Generous upper wall-time bound based on expected travel distance
        self._max_time_s = min(
            self.waypoint.max_duration_s,
            max(0.85, (self._target_dist_px / est_speed) * 2.2 + 0.55),
        )
        self._start_ts = time.monotonic()
        self._initialized = True

    def start_motion(self) -> None:
        self.joystick.start()
        self.motion_estimator.reset()
        fr = self.scrcpy_client.get_latest_frame(copy=True)
        if fr is not None:
            self.motion_estimator.update(fr.bgr)
        self._init_geometry()

    def stop_motion(self) -> None:
        self.joystick.stop()
        if self._owns_joystick:
            self.joystick.shutdown()

    async def step(
        self,
        step_index: int,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> SubLoopStepOutcome:
        cancel.raise_if_cancelled()
        if not self._initialized:
            self.start_motion()

        # Instant arrival if target is already right under the avatar
        if self._target_dist_px <= self._tol_px:
            self.joystick.stop()
            return SubLoopStepOutcome(
                status="done",
                action="already_at_waypoint",
                reason=f"dist={self._target_dist_px:.1f}px <= tol={self._tol_px:.1f}px",
                metadata={"traveled_px": 0.0, "target_px": round(self._target_dist_px, 1)},
            )

        remaining_px = max(0.0, self._target_dist_px - self._traveled_px)
        strength = (
            self.waypoint.slow_strength
            if remaining_px <= self._slow_px
            else self.waypoint.cruise_strength
        )
        self.joystick.set_direction(self._angle_deg, strength=strength, ttl_ms=450)

        await asyncio.sleep(self.waypoint.tick_ms / 1000.0)
        self._total_ticks += 1

        frame = self.scrcpy_client.get_latest_frame(copy=True)
        if frame is None:
            return SubLoopStepOutcome(status="continue", action="wait_frame")

        me, _ = self.motion_estimator.update(frame.bgr, dt_ms=self.waypoint.tick_ms)

        # 1. Instant modal popup brake (e.g. touching treasure chest / recruitment board mid-walk!)
        if me.popup_interrupt:
            self.joystick.stop()
            reason = f"interrupted_by_popup:{me.popup_reason}"
            self.telemetry.append({"tick": step_index, "popup": True, "reason": reason})
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                metadata={
                    "traveled_px": round(self._traveled_px, 1),
                    "target_px": round(self._target_dist_px, 1),
                    "popup_reason": me.popup_reason,
                },
            )

        # 2. Project background shift onto intended direction vector
        forward_px = me.dx * self._unit_bg_x + me.dy * self._unit_bg_y
        lateral_px = abs(-me.dx * self._unit_bg_y + me.dy * self._unit_bg_x)

        if forward_px > 0.6:
            self._traveled_px += forward_px
            self._lateral_drift_px += lateral_px
            self._stuck_ticks = 0
        elif me.displacement_px >= 1.8:
            # Sliding along an angled wall or obstacle edge -> partial progress but watch for stall
            self._traveled_px += max(0.0, forward_px)
            self._stuck_ticks += 1 if forward_px < 0.8 else 0
        else:
            # Give initial 2 ticks (~180ms) for virtual joystick activation & avatar acceleration
            if self._total_ticks > 2:
                self._stuck_ticks += 1

        remaining_px = max(0.0, self._target_dist_px - self._traveled_px)
        elapsed_s = time.monotonic() - self._start_ts
        self.telemetry.append(
            {
                "tick": step_index,
                "dx": round(me.dx, 2),
                "dy": round(me.dy, 2),
                "fwd_px": round(forward_px, 2),
                "traveled_px": round(self._traveled_px, 1),
                "rem_px": round(remaining_px, 1),
                "stuck": self._stuck_ticks,
            }
        )

        # 3. Clean arrival check (reached target pixel distance)
        if remaining_px <= self._tol_px:
            self.joystick.stop()
            reason = (
                f"waypoint_reached(traveled={self._traveled_px:.1f}/{self._target_dist_px:.1f}px, "
                f"angle={self._angle_deg:.0f}deg, elapsed={elapsed_s:.2f}s)"
            )
            return SubLoopStepOutcome(
                status="done",
                action="waypoint_done",
                reason=reason,
                metadata={
                    "angle_deg": round(self._angle_deg, 1),
                    "dx_px": round(-me.dx, 2),
                    "dy_px": round(-me.dy, 2),
                    "disp_px": round(me.displacement_px, 2),
                    "traveled_px": round(self._traveled_px, 1),
                    "target_px": round(self._target_dist_px, 1),
                    "box_dist": None,
                    "elapsed_s": round(elapsed_s, 2),
                },
            )

        # 4. Early wall-collision brake (stop in ~360ms instead of grinding into wall)
        if self._stuck_ticks >= self.waypoint.stuck_ticks_limit:
            self.joystick.stop()
            progress_ratio = self._traveled_px / max(1.0, self._target_dist_px)
            # If we already covered >= 78% of distance before hitting a counter/board/wall, treat as close enough
            if progress_ratio >= 0.78:
                reason = (
                    f"waypoint_reached_near_edge(traveled={self._traveled_px:.1f}/{self._target_dist_px:.1f}px, "
                    f"ratio={progress_ratio:.2f})"
                )
                return SubLoopStepOutcome(
                    status="done",
                    action="waypoint_done_edge",
                    reason=reason,
                    metadata={
                        "angle_deg": round(self._angle_deg, 1),
                        "dx_px": round(-me.dx, 2),
                        "dy_px": round(-me.dy, 2),
                        "disp_px": round(me.displacement_px, 2),
                        "traveled_px": round(self._traveled_px, 1),
                        "target_px": round(self._target_dist_px, 1),
                        "box_dist": None,
                    },
                )
            reason = (
                f"obstacle_blocked(traveled={self._traveled_px:.1f}/{self._target_dist_px:.1f}px, "
                f"angle={self._angle_deg:.0f}deg, stuck_ticks={self._stuck_ticks})"
            )
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                metadata={
                    "angle_deg": round(self._angle_deg, 1),
                    "dx_px": round(-me.dx, 2),
                    "dy_px": round(-me.dy, 2),
                    "disp_px": round(me.displacement_px, 2),
                    "traveled_px": round(self._traveled_px, 1),
                    "target_px": round(self._target_dist_px, 1),
                    "box_dist": None,
                    "blocked": True,
                },
            )

        # 5. Time cap safeguard (prevents runaway if camera hits room boundary & stops scrolling)
        if elapsed_s >= self._max_time_s:
            self.joystick.stop()
            reason = (
                f"waypoint_time_cap(traveled={self._traveled_px:.1f}/{self._target_dist_px:.1f}px, "
                f"elapsed={elapsed_s:.2f}s)"
            )
            return SubLoopStepOutcome(
                status="done",
                action="waypoint_time_cap",
                reason=reason,
                metadata={
                    "angle_deg": round(self._angle_deg, 1),
                    "dx_px": round(-me.dx, 2),
                    "dy_px": round(-me.dy, 2),
                    "disp_px": round(me.displacement_px, 2),
                    "traveled_px": round(self._traveled_px, 1),
                    "target_px": round(self._target_dist_px, 1),
                    "box_dist": None,
                },
            )

        return SubLoopStepOutcome(
            status="continue",
            action=f"walk({self._angle_deg:.0f}deg)",
            reason=f"rem={remaining_px:.0f}px",
            metadata={
                "angle_deg": round(self._angle_deg, 1),
                "strength": round(strength, 2),
                "dx_px": round(-me.dx, 2),
                "dy_px": round(-me.dy, 2),
                "disp_px": round(me.displacement_px, 2),
                "traveled_px": round(self._traveled_px, 1),
                "remaining_px": round(remaining_px, 1),
                "target_px": round(self._target_dist_px, 1),
                "box_dist": None,
            },
        )
