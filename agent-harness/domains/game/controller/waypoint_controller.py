from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import SubLoopExecutor, SubLoopStepOutcome
from domains.game.env.joystick_driver import JoystickDriver
from domains.game.env.scrcpy_client import ScrcpyClient
from domains.game.perception.motion import MotionStateEstimator


@dataclass
class WaypointGoal:
    """
    Screen-space visible waypoint (or short polyline) goal executed by the S1-B motor reflex layer.

    Each waypoint `(x_norm, y_norm)` is defined in the screen frame at motion start.
    For multi-point polylines, the controller advances seamlessly across consecutive legs
    using continuous 2D visual-odometry displacement integration (without releasing the joystick)
    and attempts local ±45° wall-slide recovery when brushing against NPCs or furniture corners.
    """

    target_x_norm: float = 0.50
    target_y_norm: float = 0.50
    waypoints: list[tuple[float, float]] = field(default_factory=list)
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
    max_duration_s: float = 10.0
    stuck_ticks_limit: int = 4
    # Local wall-slide recovery: when blocked mid-leg, try ±slide_angle_deg detours before escalating
    enable_wall_slide: bool = True
    wall_slide_angle_deg: float = 48.0
    wall_slide_ticks: int = 4
    max_wall_slide_attempts: int = 2
    # If optical flow drops out (low texture), cap by time estimate (~210 px/s at width=496)
    fallback_speed_px_per_s_at_496w: float = 210.0

    def resolved_waypoints(self) -> list[tuple[float, float]]:
        if self.waypoints:
            return [(float(x), float(y)) for x, y in self.waypoints]
        return [(float(self.target_x_norm), float(self.target_y_norm))]


class WaypointWalkController(SubLoopExecutor):
    """
    S1-B Visual-Odometry Polyline & Wall-Slide Motor Controller (25 Hz joystick / ~11 Hz LK flow).

    Features:
      1. Multi-point polyline queue (`waypoints`): walks seamlessly across 1..N screen-frame
         waypoints in one continuous joystick hold by maintaining an integrated 2D odometry position.
      2. Continuous optical-flow steering: recomputes remaining vector `(tx - cur_x, ty - cur_y)`
         every tick so lateral drift or wall-slide detours automatically re-converge on target.
      3. Local Wall-Slide Reflex: on obstacle contact, tries ±48° sidestep detours (~360ms each)
         to slip past moving NPCs or furniture corners before declaring an obstacle block.
      4. Instant Modal Popup Brake (<90ms): stops immediately on dimmed/banner popups and reports
         `interrupted_by_popup` to S1-A (TacticalController) so S1-A can dismiss and continue.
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

        # 2D odometry state in stream pixel coordinates relative to start avatar position (0, 0)
        self._cur_x_px = 0.0
        self._cur_y_px = 0.0
        self._leg_targets_px: list[tuple[float, float]] = []
        self._leg_idx = 0
        self._leg_start_dist_px = 0.0
        self._leg_traveled_px = 0.0
        self._total_traveled_px = 0.0
        self._angle_deg = 0.0
        self._tol_px = 22.0
        self._slow_px = 55.0
        self._max_time_s = waypoint.max_duration_s

        self._stuck_ticks = 0
        self._total_ticks = 0

        # Wall-slide reflex state
        self._slide_ticks_left = 0
        self._slide_angle_deg = 0.0
        self._slide_attempts_this_leg = 0
        self._slide_sign = 1.0  # alternates +1 (right) and -1 (left)
        self._last_blocked_angle_deg: float | None = None

        self.telemetry: list[dict[str, Any]] = []

    def _init_geometry(self) -> None:
        w = max(320, self.scrcpy_client.screen_width or 496)
        h = max(480, self.scrcpy_client.screen_height or 1080)
        gain = self.waypoint.camera_follow_gain
        ax = self.waypoint.avatar_x_norm
        ay = self.waypoint.avatar_y_norm

        pts = self.waypoint.resolved_waypoints()
        self._leg_targets_px = [((tx - ax) * w * gain, (ty - ay) * h * gain) for tx, ty in pts]
        self._cur_x_px = 0.0
        self._cur_y_px = 0.0
        self._leg_idx = 0

        scale = w / 496.0
        self._tol_px = self.waypoint.arrival_tolerance_px * scale
        self._slow_px = self.waypoint.slow_remaining_px * scale

        # Compute cumulative polyline length for wall-time safety bound
        prev_x, prev_y = 0.0, 0.0
        total_len = 0.0
        for tx_px, ty_px in self._leg_targets_px:
            total_len += math.hypot(tx_px - prev_x, ty_px - prev_y)
            prev_x, prev_y = tx_px, ty_px

        est_speed = max(80.0, self.waypoint.fallback_speed_px_per_s_at_496w * scale)
        slide_overhead = (
            self.waypoint.max_wall_slide_attempts
            * self.waypoint.wall_slide_ticks
            * (self.waypoint.tick_ms / 1000.0)
            if self.waypoint.enable_wall_slide
            else 0.0
        )
        self._max_time_s = min(
            self.waypoint.max_duration_s,
            max(0.85, (total_len / est_speed) * 2.2 + 0.65 + slide_overhead),
        )
        self._setup_current_leg()
        self._start_ts = time.monotonic()
        self._initialized = True

    def _setup_current_leg(self) -> None:
        tx_px, ty_px = self._leg_targets_px[self._leg_idx]
        dx = tx_px - self._cur_x_px
        dy = ty_px - self._cur_y_px
        self._leg_start_dist_px = math.hypot(dx, dy)
        self._leg_traveled_px = 0.0
        self._stuck_ticks = 0
        self._slide_ticks_left = 0
        self._slide_attempts_this_leg = 0
        if self._leg_start_dist_px > 1e-3:
            self._angle_deg = math.degrees(math.atan2(dx, -dy)) % 360.0

    def _current_leg_vector(self) -> tuple[float, float, float, float]:
        """Return (dx, dy, dist_px, heading_deg) from current odometry pose to active leg target."""
        tx_px, ty_px = self._leg_targets_px[self._leg_idx]
        dx = tx_px - self._cur_x_px
        dy = ty_px - self._cur_y_px
        dist = math.hypot(dx, dy)
        heading = math.degrees(math.atan2(dx, -dy)) % 360.0 if dist > 1e-3 else self._angle_deg
        return dx, dy, dist, heading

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

    @property
    def total_traveled_px(self) -> float:
        return self._total_traveled_px

    @property
    def displacement_xy_px(self) -> tuple[float, float]:
        return (self._cur_x_px, self._cur_y_px)

    @property
    def last_blocked_angle_deg(self) -> float | None:
        return self._last_blocked_angle_deg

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

        # Advance past any legs already within arrival tolerance
        while self._leg_idx < len(self._leg_targets_px):
            _, _, dist_px, heading_deg = self._current_leg_vector()
            if dist_px <= self._tol_px:
                if self._leg_idx + 1 < len(self._leg_targets_px):
                    self._leg_idx += 1
                    self._setup_current_leg()
                    continue
                self.joystick.stop()
                return SubLoopStepOutcome(
                    status="done",
                    action="already_at_waypoint" if self._total_ticks == 0 else "waypoint_done",
                    reason=f"dist={dist_px:.1f}px <= tol={self._tol_px:.1f}px",
                    metadata={
                        "traveled_px": round(self._total_traveled_px, 1),
                        "leg_idx": self._leg_idx,
                        "legs_total": len(self._leg_targets_px),
                        "cur_x_px": round(self._cur_x_px, 1),
                        "cur_y_px": round(self._cur_y_px, 1),
                    },
                )
            self._angle_deg = heading_deg
            break

        _, _, remaining_px, heading_deg = self._current_leg_vector()
        self._angle_deg = heading_deg

        # Choose active drive heading: wall-slide detour or direct vector toward active waypoint
        is_sliding = self._slide_ticks_left > 0
        drive_angle = self._slide_angle_deg if is_sliding else self._angle_deg
        is_final_leg = self._leg_idx == len(self._leg_targets_px) - 1
        strength = (
            self.waypoint.slow_strength
            if (is_final_leg and not is_sliding and remaining_px <= self._slow_px)
            else self.waypoint.cruise_strength
        )
        self.joystick.set_direction(drive_angle, strength=strength, ttl_ms=450)

        await asyncio.sleep(self.waypoint.tick_ms / 1000.0)
        self._total_ticks += 1
        if is_sliding:
            self._slide_ticks_left -= 1

        frame = self.scrcpy_client.get_latest_frame(copy=True)
        if frame is None:
            return SubLoopStepOutcome(status="continue", action="wait_frame")

        me, _ = self.motion_estimator.update(frame.bgr, dt_ms=self.waypoint.tick_ms)

        # 1. Instant modal popup brake (<90ms)
        if me.popup_interrupt:
            self.joystick.stop()
            reason = f"interrupted_by_popup:{me.popup_reason}"
            self.telemetry.append({"tick": step_index, "popup": True, "reason": reason})
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                metadata={
                    "traveled_px": round(self._total_traveled_px, 1),
                    "popup_reason": me.popup_reason,
                    "popup": True,
                    "cur_x_px": round(self._cur_x_px, 1),
                    "cur_y_px": round(self._cur_y_px, 1),
                },
            )

        # 2. Integrate avatar motion in world-pixel coordinates (avatar moves opposite to background shift)
        step_dx = -me.dx
        step_dy = -me.dy
        self._cur_x_px += step_dx
        self._cur_y_px += step_dy

        # Project progress along active drive direction
        rad = math.radians(drive_angle)
        drive_ux = math.sin(rad)
        drive_uy = -math.cos(rad)
        forward_px = step_dx * drive_ux + step_dy * drive_uy

        if forward_px > 0.6:
            self._leg_traveled_px += forward_px
            self._total_traveled_px += forward_px
            self._stuck_ticks = 0
        elif me.displacement_px >= 1.8:
            # Sliding along an angled surface
            self._leg_traveled_px += max(0.0, forward_px)
            self._total_traveled_px += max(0.0, forward_px)
            self._stuck_ticks += 1 if forward_px < 0.8 else 0
        else:
            if self._total_ticks > 2:
                self._stuck_ticks += 1

        _, _, remaining_px, new_heading = self._current_leg_vector()
        elapsed_s = time.monotonic() - self._start_ts
        self.telemetry.append(
            {
                "tick": step_index,
                "leg": self._leg_idx,
                "dx": round(me.dx, 2),
                "dy": round(me.dy, 2),
                "fwd_px": round(forward_px, 2),
                "traveled_px": round(self._total_traveled_px, 1),
                "rem_px": round(remaining_px, 1),
                "sliding": is_sliding,
                "stuck": self._stuck_ticks,
            }
        )

        # 3. Leg arrival check -> advance polyline or finish cleanly
        if remaining_px <= self._tol_px:
            if self._leg_idx + 1 < len(self._leg_targets_px):
                completed_leg = self._leg_idx
                self._leg_idx += 1
                self._setup_current_leg()
                return SubLoopStepOutcome(
                    status="continue",
                    action=f"leg_{completed_leg}_done->leg_{self._leg_idx}",
                    reason=f"advanced_polyline({self._leg_idx + 1}/{len(self._leg_targets_px)})",
                    metadata={
                        "angle_deg": round(drive_angle, 1),
                        "dx_px": round(step_dx, 2),
                        "dy_px": round(step_dy, 2),
                        "disp_px": round(me.displacement_px, 2),
                        "traveled_px": round(self._total_traveled_px, 1),
                        "remaining_px": round(remaining_px, 1),
                        "leg_idx": self._leg_idx,
                        "box_dist": None,
                    },
                )
            self.joystick.stop()
            reason = (
                f"waypoint_reached(legs={len(self._leg_targets_px)}, "
                f"traveled={self._total_traveled_px:.1f}px, angle={drive_angle:.0f}deg, elapsed={elapsed_s:.2f}s)"
            )
            return SubLoopStepOutcome(
                status="done",
                action="waypoint_done",
                reason=reason,
                metadata={
                    "angle_deg": round(drive_angle, 1),
                    "dx_px": round(step_dx, 2),
                    "dy_px": round(step_dy, 2),
                    "disp_px": round(me.displacement_px, 2),
                    "traveled_px": round(self._total_traveled_px, 1),
                    "remaining_px": round(remaining_px, 1),
                    "cur_x_px": round(self._cur_x_px, 1),
                    "cur_y_px": round(self._cur_y_px, 1),
                    "box_dist": None,
                    "elapsed_s": round(elapsed_s, 2),
                },
            )

        # 4. Wall collision handling: try local ±wall_slide_angle detour before escalating
        if self._stuck_ticks >= self.waypoint.stuck_ticks_limit:
            progress_ratio = 1.0 - (remaining_px / max(1.0, self._leg_start_dist_px))
            # Already within 78% of final destination before hitting counter/board/wall -> treat as reached
            if is_final_leg and progress_ratio >= 0.78:
                self.joystick.stop()
                reason = (
                    f"waypoint_reached_near_edge(traveled={self._total_traveled_px:.1f}px, "
                    f"ratio={progress_ratio:.2f})"
                )
                return SubLoopStepOutcome(
                    status="done",
                    action="waypoint_done_edge",
                    reason=reason,
                    metadata={
                        "angle_deg": round(drive_angle, 1),
                        "dx_px": round(step_dx, 2),
                        "dy_px": round(step_dy, 2),
                        "disp_px": round(me.displacement_px, 2),
                        "traveled_px": round(self._total_traveled_px, 1),
                        "cur_x_px": round(self._cur_x_px, 1),
                        "cur_y_px": round(self._cur_y_px, 1),
                        "box_dist": None,
                    },
                )

            # Local Wall-Slide Reflex: sidestep ±48° to slip past NPCs / table corners
            if (
                self.waypoint.enable_wall_slide
                and self._slide_attempts_this_leg < self.waypoint.max_wall_slide_attempts
            ):
                self._slide_attempts_this_leg += 1
                self._slide_angle_deg = (
                    new_heading + self._slide_sign * self.waypoint.wall_slide_angle_deg
                ) % 360.0
                self._slide_sign *= -1.0
                self._slide_ticks_left = self.waypoint.wall_slide_ticks
                self._stuck_ticks = 0
                return SubLoopStepOutcome(
                    status="continue",
                    action=f"wall_slide({self._slide_angle_deg:.0f}deg)",
                    reason=(
                        f"local_wall_slide_attempt={self._slide_attempts_this_leg}/"
                        f"{self.waypoint.max_wall_slide_attempts}"
                    ),
                    metadata={
                        "angle_deg": round(self._slide_angle_deg, 1),
                        "dx_px": round(step_dx, 2),
                        "dy_px": round(step_dy, 2),
                        "disp_px": round(me.displacement_px, 2),
                        "traveled_px": round(self._total_traveled_px, 1),
                        "remaining_px": round(remaining_px, 1),
                        "wall_slide": True,
                        "box_dist": None,
                    },
                )

            self.joystick.stop()
            self._last_blocked_angle_deg = new_heading
            reason = (
                f"obstacle_blocked(traveled={self._total_traveled_px:.1f}px, "
                f"rem={remaining_px:.1f}px, angle={new_heading:.0f}deg, "
                f"slides={self._slide_attempts_this_leg})"
            )
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                metadata={
                    "angle_deg": round(new_heading, 1),
                    "dx_px": round(step_dx, 2),
                    "dy_px": round(step_dy, 2),
                    "disp_px": round(me.displacement_px, 2),
                    "traveled_px": round(self._total_traveled_px, 1),
                    "remaining_px": round(remaining_px, 1),
                    "cur_x_px": round(self._cur_x_px, 1),
                    "cur_y_px": round(self._cur_y_px, 1),
                    "box_dist": None,
                    "blocked": True,
                },
            )

        # 5. Time cap safeguard: distinguish genuine travel from silent wall-stall/jitter
        if elapsed_s >= self._max_time_s:
            self.joystick.stop()
            net_disp_px = math.hypot(self._cur_x_px, self._cur_y_px)
            progress_ratio = 1.0 - (remaining_px / max(1.0, self._leg_start_dist_px))
            if net_disp_px < max(12.0, self._tol_px * 0.6) and progress_ratio < 0.35:
                self._last_blocked_angle_deg = new_heading
                reason = (
                    f"obstacle_blocked_time_cap(net={net_disp_px:.1f}px, "
                    f"traveled={self._total_traveled_px:.1f}px, rem={remaining_px:.1f}px, "
                    f"angle={new_heading:.0f}deg, elapsed={elapsed_s:.2f}s)"
                )
                return SubLoopStepOutcome(
                    status="escalate",
                    action="joystick_stop",
                    reason=reason,
                    metadata={
                        "angle_deg": round(new_heading, 1),
                        "dx_px": round(step_dx, 2),
                        "dy_px": round(step_dy, 2),
                        "disp_px": round(me.displacement_px, 2),
                        "traveled_px": round(self._total_traveled_px, 1),
                        "net_disp_px": round(net_disp_px, 1),
                        "remaining_px": round(remaining_px, 1),
                        "cur_x_px": round(self._cur_x_px, 1),
                        "cur_y_px": round(self._cur_y_px, 1),
                        "box_dist": None,
                        "blocked": True,
                    },
                )
            reason = (
                f"waypoint_time_cap(traveled={self._total_traveled_px:.1f}px, "
                f"net={net_disp_px:.1f}px, rem={remaining_px:.1f}px, elapsed={elapsed_s:.2f}s)"
            )
            return SubLoopStepOutcome(
                status="done",
                action="waypoint_time_done",
                reason=reason,
                metadata={
                    "angle_deg": round(drive_angle, 1),
                    "dx_px": round(step_dx, 2),
                    "dy_px": round(step_dy, 2),
                    "disp_px": round(me.displacement_px, 2),
                    "traveled_px": round(self._total_traveled_px, 1),
                    "net_disp_px": round(net_disp_px, 1),
                    "remaining_px": round(remaining_px, 1),
                    "cur_x_px": round(self._cur_x_px, 1),
                    "cur_y_px": round(self._cur_y_px, 1),
                    "box_dist": None,
                },
            )

        return SubLoopStepOutcome(
            status="continue",
            action=f"{'slide' if is_sliding else 'walk'}({drive_angle:.0f}deg)",
            reason=f"leg={self._leg_idx + 1}/{len(self._leg_targets_px)} rem={remaining_px:.0f}px",
            metadata={
                "angle_deg": round(drive_angle, 1),
                "dx_px": round(step_dx, 2),
                "dy_px": round(step_dy, 2),
                "disp_px": round(me.displacement_px, 2),
                "traveled_px": round(self._total_traveled_px, 1),
                "remaining_px": round(remaining_px, 1),
                "leg_idx": self._leg_idx,
                "box_dist": None,
            },
        )
