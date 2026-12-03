from __future__ import annotations

import asyncio
from typing import Any

import cv2
import numpy as np

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import run_subloop
from domains.game.controller.waypoint_controller import WaypointGoal, WaypointWalkController
from domains.game.env.scrcpy_driver import ScrcpyFrame
from domains.game.perception.motion import render_coordinate_grid_overlay


class _MovingCanvasScrcpy:
    """Simulated scrcpy client whose textured canvas translates as joystick pushes east/south."""

    def __init__(self, *, shift_per_frame: tuple[int, int] = (-25, 0), freeze_after: int = 999) -> None:
        self.screen_width = 496
        self.screen_height = 1080
        self.shift_per_frame = shift_per_frame
        self.freeze_after = freeze_after
        self.touches: list[tuple[int, int, int]] = []
        self._reads = 0

        rng = np.random.default_rng(7)
        base = np.full((1080, 496, 3), 90, dtype=np.uint8)
        for _ in range(300):
            x = int(rng.integers(30, 466))
            y = int(rng.integers(120, 960))
            r = int(rng.integers(5, 16))
            col = tuple(int(c) for c in rng.integers(35, 220, size=3))
            cv2.circle(base, (x, y), r, col, -1)
        self._base = base

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
        step = min(self._reads, self.freeze_after)
        sx = self.shift_per_frame[0] * step
        sy = self.shift_per_frame[1] * step
        shifted = np.roll(np.roll(self._base, sx, axis=1), sy, axis=0)
        self._reads += 1
        return ScrcpyFrame(
            bgr=shifted if not copy else shifted.copy(),
            width=496,
            height=1080,
            timestamp=0.0,
            frame_index=self._reads,
        )

    def inject_touch(self, action: int, x: int, y: int, **_: Any) -> None:
        self.touches.append((action, x, y))


def test_waypoint_walk_reaches_exact_distance_and_stops() -> None:
    # Target is +0.20 width to the right -> 0.20 * 496 = 99.2 px east
    # Simulated background shifts -25px per tick -> reaches ~100px in 4 ticks!
    scrcpy = _MovingCanvasScrcpy(shift_per_frame=(-25, 0))
    tracer = EventTracer()

    async def _run() -> Any:
        ctrl = WaypointWalkController(
            scrcpy_client=scrcpy,  # type: ignore[arg-type]
            waypoint=WaypointGoal(
                target_x_norm=0.70,
                target_y_norm=0.50,
                tick_ms=15,
                arrival_tolerance_px=18.0,
            ),
        )
        ctrl.start_motion()
        try:
            return await run_subloop(
                ctrl,
                tracer=tracer,
                parent_span_id=None,
                cancel=CancellationToken(),
                max_steps=20,
                timeout_seconds=5.0,
            )
        finally:
            ctrl.stop_motion()

    res = asyncio.run(_run())
    assert res.status == "success"
    assert res.steps <= 6
    assert any(ev.type == "subloop.step" for ev in tracer.events)


def test_waypoint_walk_escalates_fast_on_wall_block() -> None:
    # Canvas frozen after 1 tick -> hits obstacle immediately
    scrcpy = _MovingCanvasScrcpy(shift_per_frame=(0, 0), freeze_after=0)

    async def _run() -> Any:
        ctrl = WaypointWalkController(
            scrcpy_client=scrcpy,  # type: ignore[arg-type]
            waypoint=WaypointGoal(
                target_x_norm=0.85,
                target_y_norm=0.50,
                tick_ms=15,
                stuck_ticks_limit=3,
            ),
        )
        ctrl.start_motion()
        try:
            return await run_subloop(
                ctrl,
                tracer=EventTracer(),
                parent_span_id=None,
                cancel=CancellationToken(),
                max_steps=20,
                timeout_seconds=5.0,
            )
        finally:
            ctrl.stop_motion()

    res = asyncio.run(_run())
    assert res.status == "escalated"
    assert "obstacle_blocked" in res.reason
    assert res.steps <= 7


def test_render_coordinate_grid_overlay_produces_jpeg() -> None:
    img = np.full((1080, 496, 3), 80, dtype=np.uint8)
    jpg = render_coordinate_grid_overlay(img, resize_width=480)
    assert jpg[:2] == b"\xff\xd8"
    assert len(jpg) > 3000
