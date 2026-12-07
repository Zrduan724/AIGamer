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
    """Simulated scrcpy client whose textured canvas translates per frame or on schedule."""

    def __init__(
        self,
        *,
        shift_per_frame: tuple[int, int] = (-25, 0),
        freeze_after: int = 999,
        shift_schedule: list[tuple[int, int]] | None = None,
    ) -> None:
        self.screen_width = 496
        self.screen_height = 1080
        self.shift_per_frame = shift_per_frame
        self.freeze_after = freeze_after
        self.shift_schedule = shift_schedule
        self.touches: list[tuple[int, int, int]] = []
        self._reads = 0
        self._acc_sx = 0
        self._acc_sy = 0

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
        if self.shift_schedule is not None:
            if self._reads > 0:
                idx = min(self._reads - 1, len(self.shift_schedule) - 1)
                dx, dy = self.shift_schedule[idx]
                self._acc_sx += dx
                self._acc_sy += dy
            sx, sy = self._acc_sx, self._acc_sy
        else:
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


def test_waypoint_walk_traverses_multi_point_polyline() -> None:
    # Leg 1: (0.50, 0.50) -> (0.65, 0.50) => +74.4px East -> bg shifts (-25, 0) x 3 ticks
    # Leg 2: (0.65, 0.50) -> (0.65, 0.58) => +86.4px South -> bg shifts (0, -28) x 3 ticks
    schedule = [(-25, 0), (-25, 0), (-25, 0), (0, -28), (0, -28), (0, -28), (0, -28)]
    scrcpy = _MovingCanvasScrcpy(shift_schedule=schedule)

    async def _run() -> Any:
        ctrl = WaypointWalkController(
            scrcpy_client=scrcpy,  # type: ignore[arg-type]
            waypoint=WaypointGoal(
                waypoints=[(0.65, 0.50), (0.65, 0.58)],
                tick_ms=15,
                arrival_tolerance_px=20.0,
            ),
        )
        ctrl.start_motion()
        try:
            res = await run_subloop(
                ctrl,
                tracer=EventTracer(),
                parent_span_id=None,
                cancel=CancellationToken(),
                max_steps=20,
                timeout_seconds=5.0,
            )
            return res, ctrl
        finally:
            ctrl.stop_motion()

    res, ctrl = asyncio.run(_run())
    assert res.status == "success"
    assert "leg_0_done->leg_1" in res.summary
    dx, dy = ctrl.displacement_xy_px
    assert dx > 55.0 and dy > 65.0


def test_waypoint_walk_triggers_wall_slide_and_recovers() -> None:
    # First 5 ticks frozen (hits obstacle -> triggers wall-slide), then moves east freely!
    schedule = [(0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (-24, -10), (-24, 0), (-26, 5), (-26, 5)]
    scrcpy = _MovingCanvasScrcpy(shift_schedule=schedule)

    async def _run() -> Any:
        ctrl = WaypointWalkController(
            scrcpy_client=scrcpy,  # type: ignore[arg-type]
            waypoint=WaypointGoal(
                target_x_norm=0.70,
                target_y_norm=0.50,
                tick_ms=15,
                stuck_ticks_limit=2,
                enable_wall_slide=True,
                wall_slide_ticks=2,
                max_wall_slide_attempts=2,
                arrival_tolerance_px=22.0,
            ),
        )
        ctrl.start_motion()
        try:
            res = await run_subloop(
                ctrl,
                tracer=EventTracer(),
                parent_span_id=None,
                cancel=CancellationToken(),
                max_steps=25,
                timeout_seconds=5.0,
            )
            return res, ctrl
        finally:
            ctrl.stop_motion()

    res, ctrl = asyncio.run(_run())
    assert res.status == "success"
    assert any(t.get("sliding") for t in ctrl.telemetry)


def test_waypoint_walk_escalates_after_wall_slide_exhausted() -> None:
    scrcpy = _MovingCanvasScrcpy(shift_per_frame=(0, 0), freeze_after=0)

    async def _run() -> Any:
        ctrl = WaypointWalkController(
            scrcpy_client=scrcpy,  # type: ignore[arg-type]
            waypoint=WaypointGoal(
                target_x_norm=0.85,
                target_y_norm=0.50,
                tick_ms=15,
                stuck_ticks_limit=2,
                enable_wall_slide=True,
                wall_slide_ticks=2,
                max_wall_slide_attempts=1,
            ),
        )
        ctrl.start_motion()
        try:
            res = await run_subloop(
                ctrl,
                tracer=EventTracer(),
                parent_span_id=None,
                cancel=CancellationToken(),
                max_steps=20,
                timeout_seconds=5.0,
            )
            return res, ctrl
        finally:
            ctrl.stop_motion()

    res, ctrl = asyncio.run(_run())
    assert res.status == "escalated"
    assert "obstacle_blocked" in res.reason
    assert ctrl.last_blocked_angle_deg is not None


def test_render_coordinate_grid_overlay_produces_jpeg() -> None:
    img = np.full((1080, 496, 3), 80, dtype=np.uint8)
    jpg = render_coordinate_grid_overlay(img, resize_width=480)
    assert jpg[:2] == b"\xff\xd8"
    assert len(jpg) > 3000
