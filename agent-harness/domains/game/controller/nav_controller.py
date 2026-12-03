from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from typing import Any

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import SubLoopExecutor, SubLoopStepOutcome
from domains.game.controller.jev_client import DIRECTION_TO_DEG, JevDecisionClient, JevNavDecision
from domains.game.env.scrcpy_driver import JoystickDriver, ScrcpyClient
from domains.game.perception.motion import (
    MotionStateEstimator,
    MotionStateSnapshot,
    render_compass_overlay,
)


@dataclass
class NavigationGoal:
    """Compact specification handed from System Two to NavigationController."""

    goal: str
    target_description: str
    offscreen_hint: str = ""
    anchor_norm: tuple[float, float] = (0.50, 0.70)
    radius_norm: float = 0.14
    command_ttl_ms: int = 900
    base_strength: float = 0.88
    near_target_strength: float = 0.48
    near_distance_norm: float = 0.16
    arrival_distance_norm: float = 0.085
    reached_prob_threshold: float = 0.80
    popup_prob_threshold: float = 0.72
    resize_width: int = 450
    jpeg_quality: int = 75
    max_consecutive_stuck: int = 5
    use_box_precision_steering: bool = True


@dataclass
class NavStepTelemetry:
    step: int
    decide_ms: int
    direction: str
    angle_deg: float | None
    strength: float
    confidence: float
    target_visible_prob: float
    reached_prob: float
    popup_prob: float
    box_center: tuple[float, float] | None
    box_dist: float | None
    movement_detected: bool
    blocked_directions: list[str]
    status: str
    reason: str


class NavigationController(SubLoopExecutor):
    """
    Continuous Virtual-Joystick Navigation Controller (System One).

    Architecture (dual-frequency decoupling):
    - Fast local thread (20-25 Hz): JoystickDriver holds a persistent single touch pointer,
      smoothly interpolates angles, enforces TTL Watchdog brake, and stops within <50ms
      whenever MotionStateEstimator detects a sudden full-screen modal popup.
    - Visual decision loop (1.5-3 Hz): captures latest scrcpy BGR frame (<1 ms), renders
      an 8-direction compass overlay with red blocked-direction markers, calls Jev System One
      in one parallel fan-out (Choice + Noul + Box), and fuses compass Choice + Box geometry
      into smooth continuous steering angles with near-target slowdown.
    """

    name = "navigation_controller"

    def __init__(
        self,
        *,
        scrcpy_client: ScrcpyClient,
        jev_client: JevDecisionClient,
        nav_goal: NavigationGoal,
        joystick: JoystickDriver | None = None,
        motion_estimator: MotionStateEstimator | None = None,
    ) -> None:
        self.scrcpy_client = scrcpy_client
        self.jev_client = jev_client
        self.nav_goal = nav_goal
        self.joystick = joystick or JoystickDriver(
            scrcpy_client,
            anchor_norm=nav_goal.anchor_norm,
            radius_norm=nav_goal.radius_norm,
            motor_hz=25.0,
        )
        self.motion_estimator = motion_estimator or MotionStateEstimator()
        self._last_direction: str | None = None
        self._last_step_ts: float = time.monotonic()
        self._owns_joystick = joystick is None
        self.telemetry: list[NavStepTelemetry] = []
        self._monitor_task: asyncio.Task[None] | None = None
        self._popup_interrupted_reason: str | None = None
        self._latest_motion: MotionStateSnapshot = MotionStateSnapshot()
        self._ever_seen_target: bool = False
        self._min_box_dist_seen: float = 1.0
        self._stalled_decision_steps: int = 0

    def start_background_guard(self) -> None:
        """Start joystick motor loop and lightweight local motion/popup watcher."""
        self.joystick.start()
        self._popup_interrupted_reason = None
        self._ever_seen_target = False
        self._min_box_dist_seen = 1.0
        self._stalled_decision_steps = 0
        self.motion_estimator.reset()
        if self._monitor_task is None or self._monitor_task.done():
            self._monitor_task = asyncio.create_task(self._local_guard_loop())

    async def stop_background_guard(self) -> None:
        self.joystick.stop()
        if self._monitor_task is not None:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass
            self._monitor_task = None
        if self._owns_joystick:
            self.joystick.shutdown()

    async def _local_guard_loop(self) -> None:
        """
        Dual-cadence local guard:
        - Every 80 ms (~12.5 Hz): check modal popup dimmer/banner for instant joystick stop
        - Every 240 ms (~4 Hz): compute Lucas-Kanade background motion to avoid noisy sub-pixel stuck flags
        """
        prev_motion_t = time.monotonic()
        tick = 0
        while True:
            await asyncio.sleep(0.08)
            frame = self.scrcpy_client.get_latest_frame(copy=True)
            if frame is None:
                continue
            tick += 1
            # Fast popup-only check on every 80ms tick
            import cv2

            gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
            pop_hit, pop_reason, _ = self.motion_estimator._detect_modal_popup(frame.bgr, gray)
            if pop_hit:
                self.joystick.stop()
                self._popup_interrupted_reason = pop_reason
                continue

            # Run full optical-flow motion estimation every ~240ms (3 ticks)
            if tick % 3 == 0:
                now = time.monotonic()
                dt_ms = max(100, int((now - prev_motion_t) * 1000))
                prev_motion_t = now
                me, snap = self.motion_estimator.update(
                    frame.bgr, active_direction=self._last_direction, dt_ms=dt_ms
                )
                self._latest_motion = snap
                if me.popup_interrupt:
                    self.joystick.stop()
                    self._popup_interrupted_reason = me.popup_reason

    @staticmethod
    def _angle_from_center(cx: float, cy: float, avatar_center: tuple[float, float] = (0.50, 0.50)) -> tuple[float, float]:
        """Compute compass degrees (0=N, 90=E, 180=S, 270=W) and normalized Euclidean distance."""
        dx = cx - avatar_center[0]
        dy = cy - avatar_center[1]
        dist = math.hypot(dx, dy)
        deg = (math.degrees(math.atan2(dx, -dy))) % 360.0
        return deg, dist

    @staticmethod
    def _angular_diff(a: float, b: float) -> float:
        return abs(((a - b + 180.0) % 360.0) - 180.0)

    def _resolve_steering(
        self, decision: JevNavDecision, motion_snap: MotionStateSnapshot
    ) -> tuple[float | None, float, float | None, str]:
        """
        Fuse Jev Choice direction + Box geometry into (angle_deg, strength, box_dist, note).

        - If Jev Box is confident and agrees reasonably with Choice (and no walls are blocking),
          use exact Box vector angle so the avatar steers smoothly without 45° quantization jitter.
        - If blocked directions exist (obstacle avoidance active), trust Choice's detour arrow.
        - Slow down strength when close to the target box to prevent overshoot.
        """
        choice_dir = decision.direction
        choice_deg = DIRECTION_TO_DEG.get(choice_dir)
        box_dist: float | None = None
        box_deg: float | None = None

        if (
            decision.target_box is not None
            and decision.target_visible_prob >= 0.65
            and decision.target_box.confidence >= 0.45
        ):
            bx, by = decision.target_box.center
            box_deg, box_dist = self._angle_from_center(bx, by)

        if choice_deg is None:
            return None, 0.0, box_dist, "choice_escalate"

        angle = choice_deg
        note = f"choice({choice_dir})"

        # Use continuous box steering only when unobstructed and consistent with Jev's Choice
        if (
            self.nav_goal.use_box_precision_steering
            and box_deg is not None
            and not motion_snap.blocked_directions
            and self._angular_diff(box_deg, choice_deg) <= 50.0
        ):
            angle = box_deg
            note = f"fused_box({angle:.0f}deg,choice={choice_dir})"

        strength = self.nav_goal.base_strength
        if box_dist is not None and box_dist <= self.nav_goal.near_distance_norm:
            strength = self.nav_goal.near_target_strength
            note += "+near_slow"
        elif decision.direction_confidence < 0.55:
            strength = min(strength, 0.60)
            note += "+low_conf_slow"

        return angle, strength, box_dist, note

    async def step(
        self,
        step_index: int,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> SubLoopStepOutcome:
        cancel.raise_if_cancelled()

        # Check immediate local popup interrupt first
        if self._popup_interrupted_reason is not None:
            self.joystick.stop()
            reason = f"interrupted_by_popup:{self._popup_interrupted_reason}"
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                summary=f"Step {step_index}: local popup interrupt ({self._popup_interrupted_reason})",
            )

        frame = self.scrcpy_client.get_latest_frame(copy=True)
        if frame is None:
            await asyncio.sleep(0.05)
            return SubLoopStepOutcome(status="continue", action="wait_frame", summary="Waiting for scrcpy frame")

        t_prep0 = time.monotonic()
        motion_snap = self._latest_motion
        compass_jpg = render_compass_overlay(
            frame.bgr,
            blocked_directions=motion_snap.blocked_directions,
            resize_width=self.nav_goal.resize_width,
            jpeg_quality=self.nav_goal.jpeg_quality,
        )
        prep_ms = max(1, int((time.monotonic() - t_prep0) * 1000))

        decision = await self.jev_client.decide_navigation(
            image_bytes=compass_jpg,
            image_format="jpg",
            goal=self.nav_goal.goal,
            target_description=self.nav_goal.target_description,
            motion_feedback=motion_snap.to_prompt_dict(),
            offscreen_hint=self.nav_goal.offscreen_hint,
            include_box=True,
        )

        # Re-check local popup interrupt right after API return (could have appeared mid-flight)
        if self._popup_interrupted_reason is not None:
            self.joystick.stop()
            reason = f"interrupted_by_popup:{self._popup_interrupted_reason}"
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
                summary=f"Step {step_index}: local popup interrupt mid-flight",
            )

        if decision.popup_blocking_prob >= self.nav_goal.popup_prob_threshold:
            self.joystick.stop()
            reason = f"jev_popup_blocking(prob={decision.popup_blocking_prob:.2f})"
            self._record(step_index, decision, None, 0.0, None, motion_snap, "escalate", reason)
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
                summary=f"Step {step_index}: Jev detected blocking popup -> escalate to S2",
            )

        angle, strength, box_dist, steer_note = self._resolve_steering(decision, motion_snap)

        if decision.target_visible_prob >= 0.70:
            self._ever_seen_target = True
        if box_dist is not None:
            self._min_box_dist_seen = min(self._min_box_dist_seen, box_dist)

        # Check arrival via:
        # 1) Jev Noul reached_target,
        # 2) Box distance within arrival threshold,
        # 3) Target was approached closely and has now vanished (auto-collected pickup!)
        reached_by_noul = (
            decision.target_visible_prob >= 0.60
            and decision.reached_target_prob >= self.nav_goal.reached_prob_threshold
        )
        reached_by_box = (
            box_dist is not None and box_dist <= self.nav_goal.arrival_distance_norm
        )
        collected_and_gone = (
            self._ever_seen_target
            and self._min_box_dist_seen <= 0.24
            and decision.target_visible_prob <= 0.25
        )
        if reached_by_noul or reached_by_box or collected_and_gone:
            self.joystick.stop()
            reason = (
                f"collected_and_disappeared(min_dist={self._min_box_dist_seen:.3f},vis={decision.target_visible_prob:.2f})"
                if collected_and_gone
                else f"arrived(reached_prob={decision.reached_target_prob:.2f}, box_dist={box_dist if box_dist is not None else -1:.3f})"
            )
            self._record(step_index, decision, None, 0.0, box_dist, motion_snap, "done", reason)
            return SubLoopStepOutcome(
                status="done",
                action="done",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
                summary=f"Step {step_index}: arrived at target ({reason})",
            )

        if angle is None or decision.direction == "escalate":
            self.joystick.stop()
            reason = f"jev_escalate(conf={decision.direction_confidence:.2f})"
            self._record(step_index, decision, None, 0.0, box_dist, motion_snap, "escalate", reason)
            return SubLoopStepOutcome(
                status="escalate",
                action="escalate",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
                summary=f"Step {step_index}: Jev requested escalation",
            )

        # Only count a stalled decision step when movement is false AND Jev did not steer to a fresh direction
        if (
            self._last_direction is not None
            and not motion_snap.movement_detected
            and decision.direction == self._last_direction
        ):
            self._stalled_decision_steps += 1
        elif motion_snap.movement_detected or decision.direction != self._last_direction:
            self._stalled_decision_steps = 0

        if (
            self._stalled_decision_steps >= self.nav_goal.max_consecutive_stuck
            or len(motion_snap.blocked_directions) >= 4
        ):
            self.joystick.stop()
            reason = (
                f"stuck_limit_reached(stalled_steps={self._stalled_decision_steps}, "
                f"blocked={motion_snap.blocked_directions})"
            )
            self._record(step_index, decision, None, 0.0, box_dist, motion_snap, "escalate", reason)
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
                summary=f"Step {step_index}: consecutive stuck limit exceeded -> escalate",
            )

        # Keep TTL comfortably above real API round-trip so joystick never drops mid-step
        dynamic_ttl_ms = max(self.nav_goal.command_ttl_ms, int(decision.decide_ms * 1.65) + 250)
        self._last_direction = decision.direction
        self.joystick.set_direction(angle, strength=strength, ttl_ms=dynamic_ttl_ms)

        self._record(step_index, decision, angle, strength, box_dist, motion_snap, "continue", steer_note)
        return SubLoopStepOutcome(
            status="continue",
            action=decision.direction,
            reason=steer_note,
            timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
            summary=(
                f"Step {step_index}: {decision.direction} ({angle:.0f}deg, str={strength:.2f}, "
                f"conf={decision.direction_confidence:.2f}, vis={decision.target_visible_prob:.2f}, "
                f"reach={decision.reached_target_prob:.2f}, ms={decision.decide_ms})"
            ),
            metadata={
                "angle_deg": round(angle, 1),
                "strength": round(strength, 2),
                "box_dist": round(box_dist, 3) if box_dist is not None else None,
                "blocked": list(motion_snap.blocked_directions),
            },
        )

    def _record(
        self,
        step: int,
        decision: JevNavDecision,
        angle: float | None,
        strength: float,
        box_dist: float | None,
        motion_snap: MotionStateSnapshot,
        status: str,
        reason: str,
    ) -> None:
        self.telemetry.append(
            NavStepTelemetry(
                step=step,
                decide_ms=decision.decide_ms,
                direction=decision.direction,
                angle_deg=angle,
                strength=strength,
                confidence=decision.direction_confidence,
                target_visible_prob=decision.target_visible_prob,
                reached_prob=decision.reached_target_prob,
                popup_prob=decision.popup_blocking_prob,
                box_center=decision.target_box.center if decision.target_box else None,
                box_dist=box_dist,
                movement_detected=motion_snap.movement_detected,
                blocked_directions=list(motion_snap.blocked_directions),
                status=status,
                reason=reason,
            )
        )
