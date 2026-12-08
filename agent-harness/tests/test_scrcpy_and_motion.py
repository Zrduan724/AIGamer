from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from domains.game.env.joystick_driver import JoystickDriver
from domains.game.env.scrcpy_client import (
    AMOTION_EVENT_ACTION_DOWN,
    AMOTION_EVENT_ACTION_MOVE,
    AMOTION_EVENT_ACTION_UP,
)
from domains.game.perception.motion import MotionStateEstimator, render_compass_overlay


class _FakeScrcpyClient:
    def __init__(self, width: int = 496, height: int = 1080) -> None:
        self.screen_width = width
        self.screen_height = height
        self.events: list[tuple[int, int, int, int, float]] = []

    def inject_touch(
        self,
        action: int,
        x: int,
        y: int,
        *,
        pointer_id: int = 1,
        pressure: float = 1.0,
        **_: Any,
    ) -> None:
        self.events.append((action, x, y, pointer_id, pressure))


def test_joystick_persistent_pointer_and_ttl_watchdog() -> None:
    fake = _FakeScrcpyClient()
    joy = JoystickDriver(fake, motor_hz=50.0, max_turn_deg_per_step=45.0)
    joy.start()
    try:
        joy.set_direction(90.0, strength=1.0, ttl_ms=160)
        time.sleep(0.08)
        assert joy.is_active is True
        # Smoothly steer south without lifting touch
        joy.set_direction(180.0, strength=0.8, ttl_ms=120)
        time.sleep(0.06)
        assert joy.is_active is True
        # Wait past TTL without refreshing -> watchdog must automatically send UP
        time.sleep(0.20)
        assert joy.is_active is False
        assert joy.watchdog_stops == 1
    finally:
        joy.shutdown()

    actions = [e[0] for e in fake.events]
    assert actions[0] == AMOTION_EVENT_ACTION_DOWN
    assert AMOTION_EVENT_ACTION_MOVE in actions[1:-1]
    assert actions[-1] == AMOTION_EVENT_ACTION_UP
    # Exactly one DOWN and one UP across the entire continuous maneuver
    assert actions.count(AMOTION_EVENT_ACTION_DOWN) == 1
    assert actions.count(AMOTION_EVENT_ACTION_UP) == 1


def test_joystick_bounded_action_chunk_parks_at_neutral_without_lifting() -> None:
    fake = _FakeScrcpyClient()
    joy = JoystickDriver(fake, motor_hz=50.0, safety_idle_release_ms=1200)
    joy.start()
    try:
        joy.set_action_chunk(90.0, strength=0.7, hold_ms=100, safety_ttl_ms=1000)
        assert joy.wait_chunk_done(timeout_s=0.6) is True
        # After bounded chunk finishes, finger stays DOWN at neutral center (no UP sent yet!)
        assert joy.is_active is True
        assert joy.is_neutral_holding is True
        assert joy.neutral_brakes == 1
        assert [e[0] for e in fake.events].count(AMOTION_EVENT_ACTION_UP) == 0
        # Next chunk resumes immediately without sending a second DOWN
        joy.set_action_chunk(180.0, strength=0.5, hold_ms=80, safety_ttl_ms=1000)
        assert joy.wait_chunk_done(timeout_s=0.6) is True
        assert joy.neutral_brakes == 2
        assert [e[0] for e in fake.events].count(AMOTION_EVENT_ACTION_DOWN) == 1
    finally:
        joy.shutdown()
    assert [e[0] for e in fake.events].count(AMOTION_EVENT_ACTION_UP) == 1


def test_motion_estimator_detects_translation_stuck_and_popup() -> None:
    rng = np.random.default_rng(42)
    # Build textured synthetic playfield (900x1600 BGR)
    base = np.full((1600, 900, 3), 95, dtype=np.uint8)
    for _ in range(350):
        x = int(rng.integers(50, 850))
        y = int(rng.integers(150, 1450))
        r = int(rng.integers(6, 22))
        col = tuple(int(c) for c in rng.integers(30, 210, size=3))
        cv2.circle(base, (x, y), r, col, -1)

    est = MotionStateEstimator(min_displacement_px=3.0, stuck_threshold=2)
    est.update(base, active_direction="move_E", dt_ms=200)

    # Shift image left by 28px (avatar running East)
    shifted = np.roll(base, -28, axis=1)
    me_move, snap_move = est.update(shifted, active_direction="move_E", dt_ms=200)
    assert me_move.movement_detected is True
    assert me_move.displacement_px >= 15.0
    assert snap_move.consecutive_stuck_count == 0

    # Two stationary frames -> blocked_directions records move_E
    est.update(shifted, active_direction="move_E", dt_ms=200)
    me_stuck, snap_stuck = est.update(shifted, active_direction="move_E", dt_ms=200)
    assert me_stuck.movement_detected is False
    assert snap_stuck.consecutive_stuck_count == 2
    assert "move_E" in snap_stuck.blocked_directions

    # Full-screen dimmed modal popup -> immediate popup_interrupt
    dimmed = (shifted.astype(np.float32) * 0.45).astype(np.uint8)
    me_pop, snap_pop = est.update(dimmed, active_direction="move_E", dt_ms=200)
    assert me_pop.popup_interrupt is True
    assert snap_pop.popup_interrupt is True


def test_render_compass_overlay_outputs_valid_jpeg() -> None:
    frame = np.full((1600, 900, 3), 80, dtype=np.uint8)
    jpg = render_compass_overlay(frame, blocked_directions=["move_S"], resize_width=450)
    assert jpg[:2] == b"\xff\xd8"
    assert len(jpg) > 3000
