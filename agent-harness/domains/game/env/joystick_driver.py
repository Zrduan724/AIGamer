from __future__ import annotations

import math
import threading
import time

from domains.game.env.scrcpy_client import (
    AMOTION_EVENT_ACTION_DOWN,
    AMOTION_EVENT_ACTION_MOVE,
    AMOTION_EVENT_ACTION_UP,
    ScrcpyClient,
)


class JoystickDriver:
    """
    Stateful Floating Virtual Joystick controller running a 20-30 Hz motor loop
    on top of ScrcpyClient.

    Coordinate convention (compass degrees, screen space):
      0°   = North (Up,    dy < 0)
      90°  = East  (Right, dx > 0)
      180° = South (Down,  dy > 0)
      270° = West  (Left,  dx < 0)

    Safety guarantees:
    - Single persistent touch pointer (no repeated lift/drop between direction updates)
    - Smooth angular interpolation in the 25 Hz motor loop
    - Mandatory command TTL Watchdog: automatically releases touch if planner stalls
    """

    def __init__(
        self,
        client: ScrcpyClient,
        *,
        anchor_norm: tuple[float, float] = (0.48, 0.64),
        radius_norm: float = 0.14,
        motor_hz: float = 25.0,
        max_turn_deg_per_step: float = 35.0,
        pointer_id: int = 7,
        safety_idle_release_ms: int = 2500,
    ) -> None:
        self.client = client
        self.anchor_norm = anchor_norm
        self.radius_norm = radius_norm
        self.motor_hz = max(5.0, motor_hz)
        self.max_turn_deg_per_step = max_turn_deg_per_step
        self.pointer_id = pointer_id
        self.safety_idle_release_ms = max(400, safety_idle_release_ms)

        self._lock = threading.Lock()
        self._running = False
        self._active = False
        self._neutral_holding = False
        self._target_angle_deg: float | None = None
        self._current_angle_deg: float | None = None
        self._target_strength: float = 0.0
        self._current_strength: float = 0.0
        self._command_expires_at: float = 0.0
        self._chunk_end_at: float = 0.0
        self._chunk_mode: bool = False
        self._chunk_done_event = threading.Event()
        self._chunk_done_event.set()
        self._last_pos: tuple[int, int] | None = None
        self._watchdog_stops: int = 0
        self._neutral_brakes: int = 0
        self._thread: threading.Thread | None = None

    def _anchor_and_radius_px(self) -> tuple[int, int, float]:
        w = self.client.screen_width
        h = self.client.screen_height
        if w <= 0 or h <= 0:
            raise RuntimeError("Screen dimensions unavailable.")
        ax = int(round(self.anchor_norm[0] * w))
        ay = int(round(self.anchor_norm[1] * h))
        radius = self.radius_norm * min(w, h)
        return ax, ay, radius

    @staticmethod
    def _angle_to_offset(angle_deg: float, strength: float, radius_px: float) -> tuple[int, int]:
        rad = math.radians(angle_deg)
        mag = max(0.0, min(1.0, strength)) * radius_px
        dx = int(round(math.sin(rad) * mag))
        dy = int(round(-math.cos(rad) * mag))
        return dx, dy

    @staticmethod
    def _step_angle(current: float, target: float, max_delta: float) -> float:
        diff = ((target - current + 180.0) % 360.0) - 180.0
        if abs(diff) <= max_delta:
            return target % 360.0
        return (current + math.copysign(max_delta, diff)) % 360.0

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(
                target=self._motor_loop, name="joystick-motor-loop", daemon=True
            )
            self._thread.start()

    def set_direction(self, angle_deg: float, strength: float = 1.0, *, ttl_ms: int = 700) -> None:
        """Set desired movement direction and refresh TTL watchdog (full release on TTL expiry)."""
        now = time.monotonic()
        with self._lock:
            if not self._running:
                self._running = True
                self._thread = threading.Thread(
                    target=self._motor_loop, name="joystick-motor-loop", daemon=True
                )
                self._thread.start()
            self._chunk_mode = False
            self._neutral_holding = False
            self._target_angle_deg = angle_deg % 360.0
            self._target_strength = max(0.0, min(1.0, float(strength)))
            self._command_expires_at = now + max(0.05, ttl_ms / 1000.0)
            self._chunk_end_at = self._command_expires_at
            self._chunk_done_event.clear()

    def set_action_chunk(
        self,
        angle_deg: float,
        strength: float,
        *,
        hold_ms: int,
        safety_ttl_ms: int | None = None,
    ) -> None:
        """
        Bounded Action Chunk: push joystick along `angle_deg` at `strength` for AT MOST `hold_ms`,
        then park the finger at joystick center (Neutral Hold) so the character halts cleanly
        without lifting touch.
        """
        now = time.monotonic()
        hold_s = max(0.05, hold_ms / 1000.0)
        ttl_s = max(hold_s + 0.5, (safety_ttl_ms or self.safety_idle_release_ms) / 1000.0)
        with self._lock:
            if not self._running:
                self._running = True
                self._thread = threading.Thread(
                    target=self._motor_loop, name="joystick-motor-loop", daemon=True
                )
                self._thread.start()
            self._chunk_mode = True
            self._neutral_holding = False
            self._target_angle_deg = angle_deg % 360.0
            self._target_strength = max(0.0, min(1.0, float(strength)))
            self._chunk_end_at = now + hold_s
            self._command_expires_at = now + ttl_s
            self._chunk_done_event.clear()

    def neutral_brake(self) -> None:
        """Return held touch pointer to joystick center `(ax, ay)` without sending ACTION_UP."""
        move_to_center: tuple[int, int] | None = None
        with self._lock:
            self._target_strength = 0.0
            self._current_strength = 0.0
            self._chunk_done_event.set()
            if self._active and not self._neutral_holding:
                ax, ay, _ = self._anchor_and_radius_px()
                self._neutral_holding = True
                self._neutral_brakes += 1
                self._last_pos = (ax, ay)
                move_to_center = (ax, ay)
        if move_to_center is not None:
            try:
                self.client.inject_touch(
                    AMOTION_EVENT_ACTION_MOVE,
                    move_to_center[0],
                    move_to_center[1],
                    pointer_id=self.pointer_id,
                    pressure=1.0,
                )
            except Exception:
                pass

    def wait_chunk_done(self, timeout_s: float = 2.0) -> bool:
        """Block until the active bounded action chunk reaches Neutral Hold or stop()."""
        return self._chunk_done_event.wait(timeout=max(0.01, timeout_s))

    def stop(self) -> None:
        """Immediately release virtual joystick touch (safe to call from any thread)."""
        pos_to_release: tuple[int, int] | None = None
        with self._lock:
            self._target_strength = 0.0
            self._target_angle_deg = None
            self._command_expires_at = 0.0
            self._chunk_end_at = 0.0
            self._chunk_mode = False
            self._neutral_holding = False
            self._chunk_done_event.set()
            if self._active:
                pos_to_release = self._last_pos
                self._active = False
                self._current_angle_deg = None
                self._current_strength = 0.0
                self._last_pos = None

        if pos_to_release is not None:
            try:
                self.client.inject_touch(
                    AMOTION_EVENT_ACTION_UP,
                    pos_to_release[0],
                    pos_to_release[1],
                    pointer_id=self.pointer_id,
                    pressure=0.0,
                )
            except Exception:
                pass

    def shutdown(self) -> None:
        self.stop()
        with self._lock:
            self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._active

    @property
    def is_neutral_holding(self) -> bool:
        with self._lock:
            return self._active and self._neutral_holding

    @property
    def watchdog_stops(self) -> int:
        with self._lock:
            return self._watchdog_stops

    @property
    def neutral_brakes(self) -> int:
        with self._lock:
            return self._neutral_brakes

    def _motor_loop(self) -> None:
        period = 1.0 / self.motor_hz
        while True:
            t0 = time.monotonic()
            action_to_send: tuple[int, int, int, float] | None = None

            with self._lock:
                if not self._running:
                    break
                now = time.monotonic()
                expired = self._command_expires_at > 0.0 and now >= self._command_expires_at
                chunk_finished = (
                    self._chunk_mode
                    and self._target_strength > 0.01
                    and now >= self._chunk_end_at
                )

                if expired:
                    self._target_angle_deg = None
                    self._target_strength = 0.0
                    self._chunk_mode = False
                    self._neutral_holding = False
                    self._command_expires_at = 0.0
                    self._chunk_done_event.set()
                    if self._active and self._last_pos is not None:
                        self._watchdog_stops += 1
                        action_to_send = (
                            AMOTION_EVENT_ACTION_UP,
                            self._last_pos[0],
                            self._last_pos[1],
                            0.0,
                        )
                        self._active = False
                        self._current_angle_deg = None
                        self._current_strength = 0.0
                        self._last_pos = None
                elif chunk_finished:
                    self._target_strength = 0.0
                    self._current_strength = 0.0
                    self._chunk_done_event.set()
                    if self._active and not self._neutral_holding:
                        ax, ay, _ = self._anchor_and_radius_px()
                        self._neutral_holding = True
                        self._neutral_brakes += 1
                        self._last_pos = (ax, ay)
                        action_to_send = (AMOTION_EVENT_ACTION_MOVE, ax, ay, 1.0)
                elif self._target_angle_deg is not None and self._target_strength > 0.01:
                    ax, ay, radius = self._anchor_and_radius_px()
                    self._neutral_holding = False
                    if not self._active:
                        self._active = True
                        self._current_angle_deg = self._target_angle_deg
                        self._current_strength = self._target_strength
                        self._last_pos = (ax, ay)
                        action_to_send = (AMOTION_EVENT_ACTION_DOWN, ax, ay, 1.0)
                    else:
                        if self._current_angle_deg is None:
                            self._current_angle_deg = self._target_angle_deg
                        else:
                            self._current_angle_deg = self._step_angle(
                                self._current_angle_deg,
                                self._target_angle_deg,
                                self.max_turn_deg_per_step,
                            )
                        self._current_strength = (
                            0.6 * self._current_strength + 0.4 * self._target_strength
                        )
                        dx, dy = self._angle_to_offset(
                            self._current_angle_deg, self._current_strength, radius
                        )
                        nx, ny = ax + dx, ay + dy
                        self._last_pos = (nx, ny)
                        action_to_send = (AMOTION_EVENT_ACTION_MOVE, nx, ny, 1.0)

            if action_to_send is not None:
                act, x, y, pressure = action_to_send
                try:
                    self.client.inject_touch(
                        act, x, y, pointer_id=self.pointer_id, pressure=pressure
                    )
                except Exception:
                    pass

            elapsed = time.monotonic() - t0
            sleep_s = period - elapsed
            if sleep_s > 0:
                time.sleep(sleep_s)
