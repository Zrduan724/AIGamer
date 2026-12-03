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
from domains.game.controller.jev_client import DIRECTION_TO_DEG, JevDecisionClient, JevNavDecision
from domains.game.env.scrcpy_driver import JoystickDriver, ScrcpyClient
from domains.game.perception.motion import (
    MotionStateEstimator,
    MotionStateSnapshot,
    render_compass_overlay,
)


# Lumine-2-inspired Bounded Action Chunk profiles:
# Decouple physical movement duration & displacement from cloud API RTT.
# (strength, hold_ms, max_displacement_px_at_900w, pipelined)
PACE_PROFILES: dict[str, tuple[float, int, float, bool]] = {
    "cruise": (0.78, 480, 72.0, True),
    "cautious": (0.60, 260, 38.0, False),
    "nudge": (0.45, 150, 18.0, False),
}


@dataclass
class NavigationGoal:
    """Compact specification handed from System Two to NavigationController."""

    goal: str
    target_description: str
    offscreen_hint: str = ""
    anchor_norm: tuple[float, float] = (0.50, 0.70)
    radius_norm: float = 0.14
    safety_ttl_ms: int = 2200
    base_strength: float = 0.78
    near_target_strength: float = 0.45
    near_distance_norm: float = 0.16
    arrival_distance_norm: float = 0.085
    reached_prob_threshold: float = 0.80
    popup_prob_threshold: float = 0.72
    resize_width: int = 450
    jpeg_quality: int = 75
    max_consecutive_stuck: int = 4
    use_box_precision_steering: bool = True
    # Bounded step-and-settle timing (settle pause after neutral brake before capturing aligned next frame)
    settle_after_brake_ms: int = 45
    # Pipelined cruise pre-capture lead time before chunk ends
    cruise_pre_capture_delay_ms: int = 130
    # Gate low-confidence `escalate` during off-screen corridor search
    escalate_conf_threshold: float = 0.72
    min_fallback_move_prob: float = 0.18
    popup_examples_hint: str = "reward overlays, confirmation dialogs, or blocking story dialogues"


@dataclass
class NavStepTelemetry:
    step: int
    decide_ms: int
    direction: str
    pace: str
    hold_ms: int
    chunk_disp_px: float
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
    Bounded-Chunk Virtual-Joystick Navigation Controller (System One).

    Aligns perception, visual decision, and continuous joystick actuation (inspired by Lumine 2):
    1. Bounded Action Chunks with Neutral Hold:
       Each Jev decision authorizes a bounded movement chunk `(angle, strength, hold_ms, max_disp_px)`.
       When time OR displacement budget expires (or local optical flow detects wall contact),
       JoystickDriver immediately parks the finger back at joystick center (Neutral Hold, keeping
       ACTION_DOWN alive for 0 ms restart lag) instead of blindly running during API RTT.
    2. Adaptive Dual-Cadence Alignment:
       - `cruise` (open space, unobstructed, far target): pipelined chunk (~480 ms) whose pre-capture
         starts ~130 ms in, so the next Jev decision lands right as the chunk finishes.
       - `cautious` / `nudge` (near obstacles, doorways, or target): bounded step-and-settle
         (150–260 ms) -> Neutral Brake -> capture settled frame at the exact landing position -> Jev.
    3. Fast Local Guard (~12.5 Hz popup brake + ~7 Hz displacement/wall monitor):
       Halts immediately on modal popups (<80 ms) and cuts off a chunk mid-flight if displacement
       limit is reached or wall contact occurs (~280 ms).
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
            safety_idle_release_ms=nav_goal.safety_ttl_ms,
        )
        # Tighter stuck_threshold=2 on 140ms motion ticks -> ~280ms wall contact response
        self.motion_estimator = motion_estimator or MotionStateEstimator(
            min_displacement_px=2.0,
            stuck_threshold=2,
        )
        self._last_direction: str | None = None
        self._owns_joystick = joystick is None
        self.telemetry: list[NavStepTelemetry] = []
        self._monitor_task: asyncio.Task[None] | None = None
        self._popup_interrupted_reason: str | None = None
        self._latest_motion: MotionStateSnapshot = MotionStateSnapshot()
        self._ever_seen_target: bool = False
        self._min_box_dist_seen: float = 1.0
        self._stalled_decision_steps: int = 0

        # Active chunk physical budget tracking (updated by background guard)
        self._chunk_disp_px: float = 0.0
        self._chunk_dx_px: float = 0.0
        self._chunk_dy_px: float = 0.0
        self._chunk_max_disp_px: float = 9999.0
        self._chunk_wall_braked: bool = False

    def start_background_guard(self) -> None:
        """Start joystick motor loop and dual-cadence local popup/motion guard."""
        self.joystick.start()
        self._popup_interrupted_reason = None
        self._ever_seen_target = False
        self._min_box_dist_seen = 1.0
        self._stalled_decision_steps = 0
        self._chunk_disp_px = 0.0
        self._chunk_max_disp_px = 9999.0
        self._chunk_wall_braked = False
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
        - Every 70 ms (~14 Hz): modal popup dimmer/banner check -> immediate ACTION_UP stop
        - Every 140 ms (~7 Hz): Lucas-Kanade displacement check ->
            (a) Neutral-brake early if cumulative chunk displacement exceeds budget
            (b) Neutral-brake early on wall contact (consecutive_stuck >= 2)
        """
        prev_motion_t = time.monotonic()
        tick = 0
        while True:
            await asyncio.sleep(0.07)
            frame = self.scrcpy_client.get_latest_frame(copy=True)
            if frame is None:
                continue
            tick += 1

            gray = cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2GRAY)
            pop_hit, pop_reason, _ = self.motion_estimator._detect_modal_popup(frame.bgr, gray)
            if pop_hit:
                self.joystick.stop()
                self._popup_interrupted_reason = pop_reason
                continue

            if tick % 2 == 0:
                now = time.monotonic()
                dt_ms = max(70, int((now - prev_motion_t) * 1000))
                prev_motion_t = now
                # Only attribute stuck/movement to active_direction while joystick is actively pushing
                actively_pushing = self.joystick.is_active and not self.joystick.is_neutral_holding
                dir_for_est = self._last_direction if actively_pushing else None
                me, snap = self.motion_estimator.update(
                    frame.bgr, active_direction=dir_for_est, dt_ms=dt_ms
                )
                self._latest_motion = snap
                if me.popup_interrupt:
                    self.joystick.stop()
                    self._popup_interrupted_reason = me.popup_reason
                    continue

                if actively_pushing:
                    if me.movement_detected:
                        self._chunk_disp_px += me.displacement_px
                        # Avatar movement vector in world coords is opposite of background shift
                        self._chunk_dx_px += -me.dx
                        self._chunk_dy_px += -me.dy
                        if self._chunk_disp_px >= self._chunk_max_disp_px:
                            self.joystick.neutral_brake()
                    elif snap.consecutive_stuck_count >= self.motion_estimator.stuck_threshold:
                        self._chunk_wall_braked = True
                        self.joystick.neutral_brake()

    @staticmethod
    def _angle_from_center(
        cx: float, cy: float, avatar_center: tuple[float, float] = (0.50, 0.50)
    ) -> tuple[float, float]:
        dx = cx - avatar_center[0]
        dy = cy - avatar_center[1]
        dist = math.hypot(dx, dy)
        deg = (math.degrees(math.atan2(dx, -dy))) % 360.0
        return deg, dist

    @staticmethod
    def _angular_diff(a: float, b: float) -> float:
        return abs(((a - b + 180.0) % 360.0) - 180.0)

    def _resolve_chunk_plan(
        self, decision: JevNavDecision, motion_snap: MotionStateSnapshot
    ) -> tuple[float | None, float, int, float, bool, float | None, str]:
        """
        Fuse Jev Choice + step_pace + Box geometry into a Bounded Action Chunk:
          (angle_deg, strength, hold_ms, max_disp_px, pipelined, box_dist, note)
        """
        choice_dir = decision.direction
        choice_deg = DIRECTION_TO_DEG.get(choice_dir)
        box_dist: float | None = None
        box_deg: float | None = None
        fallback_used = False

        if (
            decision.target_box is not None
            and decision.target_visible_prob >= 0.65
            and decision.target_box.confidence >= 0.45
        ):
            bx, by = decision.target_box.center
            box_deg, box_dist = self._angle_from_center(bx, by)

        # Gate low-confidence `escalate` (common during off-screen corridor exploration):
        # if Jev is uncertain about escalating AND a non-blocked movement arrow has reasonable probability,
        # keep pushing along the best open arrow instead of wasting a slow System Two turn.
        if choice_deg is None:
            blocked_set = set(motion_snap.blocked_directions)
            if (
                decision.direction_confidence < self.nav_goal.escalate_conf_threshold
                and decision.direction_probabilities
            ):
                candidates = [
                    (d, p)
                    for d, p in decision.direction_probabilities.items()
                    if d in DIRECTION_TO_DEG and d not in blocked_set
                ]
                if candidates:
                    best_dir, best_prob = max(candidates, key=lambda kv: kv[1])
                    if best_prob >= self.nav_goal.min_fallback_move_prob:
                        choice_dir = best_dir
                        choice_deg = DIRECTION_TO_DEG[best_dir]
                        fallback_used = True

        if choice_deg is None:
            return None, 0.0, 0, 0.0, False, box_dist, "choice_escalate"

        # Determine effective pace (conservative override near walls, blocked dirs, or close target)
        pace = decision.step_pace if decision.step_pace in PACE_PROFILES else "cautious"
        if box_dist is not None and box_dist <= self.nav_goal.near_distance_norm:
            pace = "nudge"
        elif fallback_used or motion_snap.blocked_directions or decision.direction_confidence < 0.60:
            if pace == "cruise":
                pace = "cautious"

        strength, hold_ms, base_max_disp, pipelined = PACE_PROFILES[pace]
        strength = min(strength, self.nav_goal.base_strength)
        if pace == "nudge":
            strength = min(strength, self.nav_goal.near_target_strength)

        # Scale displacement cap to current stream width (reference width = 900px)
        w = max(320, self.scrcpy_client.screen_width or 496)
        max_disp_px = base_max_disp * (w / 900.0)

        angle = choice_deg
        note = f"fallback({choice_dir})/{pace}" if fallback_used else f"choice({choice_dir})/{pace}"

        # Fuse continuous Box angle ONLY when unobstructed, cruise/open clearance, and tightly aligned (<28 deg)
        if (
            self.nav_goal.use_box_precision_steering
            and box_deg is not None
            and not motion_snap.blocked_directions
            and pace in ("cruise", "cautious")
            and self._angular_diff(box_deg, choice_deg) <= 28.0
        ):
            angle = box_deg
            note = f"box({angle:.0f}deg,{choice_dir})/{pace}"

        return angle, strength, hold_ms, max_disp_px, pipelined, box_dist, note

    async def step(
        self,
        step_index: int,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> SubLoopStepOutcome:
        cancel.raise_if_cancelled()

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
            popup_examples_hint=self.nav_goal.popup_examples_hint,
            include_box=True,
        )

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
            self._record(step_index, decision, "nudge", 0, 0.0, None, 0.0, None, motion_snap, "escalate", reason)
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
                summary=f"Step {step_index}: Jev detected blocking popup -> escalate to S2",
            )

        angle, strength, hold_ms, max_disp_px, pipelined, box_dist, steer_note = self._resolve_chunk_plan(
            decision, motion_snap
        )

        if decision.target_visible_prob >= 0.70:
            self._ever_seen_target = True
        if box_dist is not None:
            self._min_box_dist_seen = min(self._min_box_dist_seen, box_dist)

        reached_by_noul = (
            decision.target_visible_prob >= 0.60
            and decision.reached_target_prob >= self.nav_goal.reached_prob_threshold
        )
        reached_by_box = box_dist is not None and box_dist <= self.nav_goal.arrival_distance_norm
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
            self._record(step_index, decision, decision.step_pace, 0, 0.0, None, 0.0, box_dist, motion_snap, "done", reason)
            return SubLoopStepOutcome(
                status="done",
                action="done",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
                summary=f"Step {step_index}: arrived at target ({reason})",
            )

        if angle is None:
            self.joystick.stop()
            reason = f"jev_escalate(conf={decision.direction_confidence:.2f})"
            self._record(step_index, decision, decision.step_pace, 0, 0.0, None, 0.0, box_dist, motion_snap, "escalate", reason)
            return SubLoopStepOutcome(
                status="escalate",
                action="escalate",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
                summary=f"Step {step_index}: Jev requested escalation",
            )

        effective_dir = decision.direction if decision.direction in DIRECTION_TO_DEG else steer_note.split("(")[1].split(")")[0]

        if (
            self._last_direction is not None
            and (self._chunk_wall_braked or not motion_snap.movement_detected)
            and effective_dir == self._last_direction
        ):
            self._stalled_decision_steps += 1
        elif motion_snap.movement_detected or effective_dir != self._last_direction:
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
            self._record(step_index, decision, decision.step_pace, 0, 0.0, None, 0.0, box_dist, motion_snap, "escalate", reason)
            return SubLoopStepOutcome(
                status="escalate",
                action="joystick_stop",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms},
                summary=f"Step {step_index}: consecutive stuck limit exceeded -> escalate",
            )

        # Execute Bounded Action Chunk (decoupled from API latency!)
        self._chunk_disp_px = 0.0
        self._chunk_dx_px = 0.0
        self._chunk_dy_px = 0.0
        self._chunk_max_disp_px = max_disp_px
        self._chunk_wall_braked = False
        self._last_direction = effective_dir
        self.joystick.set_action_chunk(
            angle,
            strength=strength,
            hold_ms=hold_ms,
            safety_ttl_ms=self.nav_goal.safety_ttl_ms,
        )

        # Adaptive perception-action cadence alignment:
        # - Pipelined cruise: let movement run briefly (~130ms) so next frame advances smoothly while overlapping API RTT
        # - Bounded cautious/nudge: wait until chunk reaches Neutral Hold + brief settle so next frame matches exact landing spot
        if pipelined:
            await asyncio.sleep(min(hold_ms, self.nav_goal.cruise_pre_capture_delay_ms) / 1000.0)
        else:
            await asyncio.to_thread(self.joystick.wait_chunk_done, (hold_ms / 1000.0) + 0.12)
            if self.nav_goal.settle_after_brake_ms > 0:
                await asyncio.sleep(self.nav_goal.settle_after_brake_ms / 1000.0)

        if self._chunk_wall_braked:
            steer_note += "+wall_brake"

        self._record(
            step_index,
            decision,
            decision.step_pace,
            hold_ms,
            self._chunk_disp_px,
            angle,
            strength,
            box_dist,
            motion_snap,
            "continue",
            steer_note,
        )
        return SubLoopStepOutcome(
            status="continue",
            action=decision.direction,
            reason=steer_note,
            timings_ms={"prep_ms": prep_ms, "decide_ms": decision.decide_ms, "hold_ms": hold_ms},
            summary=(
                f"Step {step_index}: {decision.direction} ({angle:.0f}deg, str={strength:.2f}, "
                f"hold={hold_ms}ms, disp={self._chunk_disp_px:.1f}px, pace={decision.step_pace}, "
                f"vis={decision.target_visible_prob:.2f}, reach={decision.reached_target_prob:.2f}, ms={decision.decide_ms})"
            ),
            metadata={
                "angle_deg": round(angle, 1),
                "strength": round(strength, 2),
                "hold_ms": hold_ms,
                "pace": decision.step_pace,
                "dx_px": round(self._chunk_dx_px, 2),
                "dy_px": round(self._chunk_dy_px, 2),
                "disp_px": round(self._chunk_disp_px, 2),
                "chunk_disp_px": round(self._chunk_disp_px, 1),
                "box_dist": round(box_dist, 3) if box_dist is not None else None,
                "box_center": (
                    [round(decision.target_box.center[0], 3), round(decision.target_box.center[1], 3)]
                    if decision.target_box
                    else None
                ),
                "blocked": list(motion_snap.blocked_directions),
            },
        )

    def _record(
        self,
        step: int,
        decision: JevNavDecision,
        pace: str,
        hold_ms: int,
        chunk_disp_px: float,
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
                pace=pace,
                hold_ms=hold_ms,
                chunk_disp_px=chunk_disp_px,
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
