from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import run_subloop
from domains.game.controller.jev_client import JevBox, JevNavDecision
from domains.game.controller.nav_controller import NavigationController, NavigationGoal
from domains.game.env.scrcpy_driver import ScrcpyFrame


class _FakeScrcpy:
    def __init__(self) -> None:
        self.screen_width = 496
        self.screen_height = 1080
        self.touches: list[tuple[int, int, int]] = []
        self._frame = ScrcpyFrame(
            bgr=np.full((1080, 496, 3), 90, dtype=np.uint8),
            width=496,
            height=1080,
            timestamp=0.0,
            frame_index=1,
        )

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
        return self._frame

    def inject_touch(self, action: int, x: int, y: int, **_: Any) -> None:
        self.touches.append((action, x, y))


class _ScriptedJevClient:
    def __init__(self, decisions: list[JevNavDecision]) -> None:
        self._decisions = list(decisions)
        self.calls = 0

    async def decide_navigation(self, **_: Any) -> JevNavDecision:
        idx = min(self.calls, len(self._decisions) - 1)
        self.calls += 1
        return self._decisions[idx]


def test_nav_controller_fuses_box_and_arrives() -> None:
    scrcpy = _FakeScrcpy()
    jev = _ScriptedJevClient(
        [
            JevNavDecision(
                direction="move_N",
                direction_confidence=0.92,
                target_visible_prob=0.95,
                reached_target_prob=0.20,
                popup_blocking_prob=0.04,
                target_box=JevBox(left=0.45, top=0.25, right=0.55, bottom=0.35, confidence=0.80),
                decide_ms=420,
            ),
            JevNavDecision(
                direction="move_N",
                direction_confidence=0.88,
                target_visible_prob=0.96,
                reached_target_prob=0.88,
                popup_blocking_prob=0.03,
                target_box=JevBox(left=0.46, top=0.44, right=0.54, bottom=0.52, confidence=0.85),
                decide_ms=410,
            ),
        ]
    )

    async def _run() -> Any:
        ctrl = NavigationController(
            scrcpy_client=scrcpy,  # type: ignore[arg-type]
            jev_client=jev,  # type: ignore[arg-type]
            nav_goal=NavigationGoal(goal="Walk north to NPC", target_description="NPC"),
        )
        ctrl.start_background_guard()
        try:
            return await run_subloop(
                ctrl,
                tracer=EventTracer(),
                parent_span_id=None,
                cancel=CancellationToken(),
                max_steps=5,
                timeout_seconds=10.0,
            ), ctrl
        finally:
            await ctrl.stop_background_guard()

    result, ctrl = asyncio.run(_run())
    assert result.status == "success"
    assert result.steps == 2
    assert len(ctrl.telemetry) == 2
    assert ctrl.telemetry[0].status == "continue"
    assert ctrl.telemetry[0].angle_deg is not None
    assert ctrl.telemetry[1].status == "done"


def test_nav_controller_escalates_on_jev_popup() -> None:
    scrcpy = _FakeScrcpy()
    jev = _ScriptedJevClient(
        [
            JevNavDecision(
                direction="escalate",
                direction_confidence=0.55,
                target_visible_prob=0.05,
                reached_target_prob=0.10,
                popup_blocking_prob=0.97,
                decide_ms=450,
            )
        ]
    )

    async def _run() -> Any:
        ctrl = NavigationController(
            scrcpy_client=scrcpy,  # type: ignore[arg-type]
            jev_client=jev,  # type: ignore[arg-type]
            nav_goal=NavigationGoal(goal="Walk north to NPC", target_description="NPC"),
        )
        ctrl.start_background_guard()
        try:
            return await run_subloop(
                ctrl,
                tracer=EventTracer(),
                parent_span_id=None,
                cancel=CancellationToken(),
                max_steps=5,
                timeout_seconds=10.0,
            )
        finally:
            await ctrl.stop_background_guard()

    result = asyncio.run(_run())
    assert result.status == "escalated"
    assert "jev_popup_blocking" in result.reason


def test_nav_controller_gates_low_confidence_escalate_with_open_direction() -> None:
    scrcpy = _FakeScrcpy()
    jev = _ScriptedJevClient(
        [
            JevNavDecision(
                direction="escalate",
                direction_confidence=0.45,
                direction_probabilities={
                    "escalate": 0.45,
                    "move_S": 0.36,
                    "move_W": 0.12,
                },
                target_visible_prob=0.10,
                reached_target_prob=0.05,
                popup_blocking_prob=0.04,
                decide_ms=420,
            ),
            JevNavDecision(
                direction="move_S",
                direction_confidence=0.90,
                target_visible_prob=0.95,
                reached_target_prob=0.90,
                popup_blocking_prob=0.02,
                decide_ms=410,
            ),
        ]
    )

    async def _run() -> Any:
        ctrl = NavigationController(
            scrcpy_client=scrcpy,  # type: ignore[arg-type]
            jev_client=jev,  # type: ignore[arg-type]
            nav_goal=NavigationGoal(
                goal="Explore south hall",
                target_description="recruitment board",
                settle_after_brake_ms=5,
            ),
        )
        ctrl.start_background_guard()
        try:
            return await run_subloop(
                ctrl,
                tracer=EventTracer(),
                parent_span_id=None,
                cancel=CancellationToken(),
                max_steps=4,
                timeout_seconds=10.0,
            ), ctrl
        finally:
            await ctrl.stop_background_guard()

    result, ctrl = asyncio.run(_run())
    assert result.status == "success"
    assert result.steps == 2
    assert "fallback(move_S)" in ctrl.telemetry[0].reason
