from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import run_subloop
from domains.game.controller.gui_controller import GuiController, GuiGoal
from domains.game.controller.jev_client import JevBox, JevGuiDecision, JevNavDecision
from domains.game.env.scrcpy_driver import ScrcpyFrame
from domains.game.tools.controller_tools import RunGuiControllerArgs
from domains.game.workflows.orchestrator import GameTaskOrchestrator, TaskStage


class _FakeScrcpy:
    def __init__(self) -> None:
        self.screen_width = 496
        self.screen_height = 1080
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []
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

    def tap(self, x: int, y: int, **_: Any) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **_: Any) -> None:
        self.swipes.append((x1, y1, x2, y2))

    def inject_touch(self, action: int, x: int, y: int, **_: Any) -> None:
        self.touches.append((action, x, y))


class _ScriptedDualJevClient:
    def __init__(
        self,
        gui_decisions: list[JevGuiDecision],
        nav_decisions: list[JevNavDecision],
    ) -> None:
        self._gui = list(gui_decisions)
        self._nav = list(nav_decisions)
        self.gui_calls = 0
        self.nav_calls = 0

    async def decide_gui(self, **_: Any) -> JevGuiDecision:
        idx = min(self.gui_calls, len(self._gui) - 1)
        self.gui_calls += 1
        return self._gui[idx]

    async def decide_navigation(self, **_: Any) -> JevNavDecision:
        idx = min(self.nav_calls, len(self._nav) - 1)
        self.nav_calls += 1
        return self._nav[idx]


def test_gui_controller_scrolls_clicks_and_completes() -> None:
    scrcpy = _FakeScrcpy()
    jev = _ScriptedDualJevClient(
        gui_decisions=[
            JevGuiDecision(
                action="scroll_down",
                action_confidence=0.88,
                goal_completed_prob=0.05,
                target_visible_prob=0.10,
                popup_blocking_prob=0.02,
                decide_ms=420,
            ),
            JevGuiDecision(
                action="click_target",
                action_confidence=0.94,
                goal_completed_prob=0.05,
                target_visible_prob=0.95,
                popup_blocking_prob=0.02,
                target_box=JevBox(left=0.40, top=0.50, right=0.50, bottom=0.56, confidence=0.84),
                decide_ms=430,
            ),
            JevGuiDecision(
                action="done",
                action_confidence=0.96,
                goal_completed_prob=0.95,
                target_visible_prob=0.10,
                popup_blocking_prob=0.01,
                decide_ms=400,
            ),
        ],
        nav_decisions=[],
    )

    async def _run() -> Any:
        ctrl = GuiController(
            scrcpy_client=scrcpy,  # type: ignore[arg-type]
            jev_client=jev,  # type: ignore[arg-type]
            gui_goal=GuiGoal(
                objective="Open clinic idle reward",
                target_description="blue arrow next to clinic idle reward",
                completion_criteria="Clinic room is open",
                settle_delay_s=0.01,
            ),
        )
        return await run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=6,
            timeout_seconds=10.0,
        )

    res = asyncio.run(_run())
    assert res.status == "success"
    assert res.steps == 3
    assert len(scrcpy.swipes) == 1
    assert len(scrcpy.taps) == 1
    # Tap center of (0.45 * 496 = 223, 0.53 * 1080 = 572)
    assert abs(scrcpy.taps[0][0] - 223) <= 2
    assert abs(scrcpy.taps[0][1] - 572) <= 2


def test_orchestrator_recovers_popup_during_nav_then_finishes_gui_stage() -> None:
    """
    End-to-end dual-controller verification:
      Stage 1 (nav): Jev detects modal popup -> nav escalates -> Orchestrator invokes GuiController
                     to dismiss popup -> Orchestrator resumes nav -> nav arrives!
      Stage 2 (gui): Tap '回城' button and verify arrival in town.
    """
    scrcpy = _FakeScrcpy()
    jev = _ScriptedDualJevClient(
        nav_decisions=[
            # First nav call interrupted by reward popup
            JevNavDecision(
                direction="escalate",
                direction_confidence=0.60,
                target_visible_prob=0.05,
                reached_target_prob=0.05,
                popup_blocking_prob=0.96,
                decide_ms=410,
            ),
            # Resumed nav call after popup dismissed -> arrives at target
            JevNavDecision(
                direction="move_N",
                direction_confidence=0.92,
                target_visible_prob=0.96,
                reached_target_prob=0.91,
                popup_blocking_prob=0.02,
                target_box=JevBox(left=0.46, top=0.45, right=0.54, bottom=0.53, confidence=0.86),
                decide_ms=400,
            ),
        ],
        gui_decisions=[
            # Recovery step 1: dismiss popup
            JevGuiDecision(
                action="dismiss_popup",
                action_confidence=0.93,
                goal_completed_prob=0.05,
                target_visible_prob=0.05,
                popup_blocking_prob=0.95,
                popup_close_box=JevBox(left=0.40, top=0.82, right=0.60, bottom=0.88, confidence=0.80),
                decide_ms=390,
            ),
            # Recovery step 2: popup cleared
            JevGuiDecision(
                action="done",
                action_confidence=0.95,
                goal_completed_prob=0.93,
                target_visible_prob=0.10,
                popup_blocking_prob=0.04,
                decide_ms=380,
            ),
            # Stage 2 step 1: tap '回城'
            JevGuiDecision(
                action="click_target",
                action_confidence=0.94,
                goal_completed_prob=0.05,
                target_visible_prob=0.97,
                popup_blocking_prob=0.02,
                target_box=JevBox(left=0.80, top=0.90, right=0.96, bottom=0.98, confidence=0.90),
                decide_ms=400,
            ),
            # Stage 2 step 2: town visible -> done
            JevGuiDecision(
                action="done",
                action_confidence=0.97,
                goal_completed_prob=0.96,
                target_visible_prob=0.05,
                popup_blocking_prob=0.01,
                decide_ms=390,
            ),
        ],
    )

    orch = GameTaskOrchestrator(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        jev_client=jev,  # type: ignore[arg-type]
    )
    stages = [
        TaskStage(
            name="collect_in_clinic",
            controller="nav",
            args={
                "goal": "Walk to treasure NPC",
                "target_description": "NPC with gift box",
                "max_steps": 4,
                "timeout_seconds": 10.0,
            },
            popup_dismiss_args={
                "objective": "Dismiss popup",
                "target_description": "popup close button",
                "completion_criteria": "No popup visible",
                "max_steps": 3,
                "timeout_seconds": 8.0,
            },
        ),
        TaskStage(
            name="return_to_town",
            controller="gui",
            args={
                "objective": "Tap return to town button",
                "target_description": "bottom-right '回城' button",
                "completion_criteria": "Outdoor town map visible",
                "max_steps": 4,
                "timeout_seconds": 8.0,
            },
        ),
    ]

    report = asyncio.run(orch.run_stages("clinic_full_loop_test", stages))
    assert report.ok is True
    assert len(report.stages) == 2
    assert report.stages[0].ok is True
    assert report.stages[0].recoveries == 1
    assert report.stages[1].ok is True
    assert len(scrcpy.taps) == 2
    assert any(ev.type == "orchestrator.popup_recovery" for ev in orch.tracer.events)


def test_gui_args_normalizes_action_aliases() -> None:
    # Regression guard for LLM passing ["tap", "wait"] instead of ["click_target", "wait"]
    args = RunGuiControllerArgs(
        objective="Tap clinic bubble",
        target_description="white house bubble",
        completion_criteria="Clinic visible",
        allowed_actions=["tap", "wait"],  # type: ignore[list-item]
    )
    assert "click_target" in args.allowed_actions
    assert "wait" in args.allowed_actions


def test_gui_detects_dark_loading_screen() -> None:
    dark = np.zeros((1080, 496, 3), dtype=np.uint8)
    # Bright small center logo on pure black background
    dark[460:620, 160:336] = 180
    bright = np.full((1080, 496, 3), 90, dtype=np.uint8)
    assert GuiController._is_dark_loading_screen(dark) is True
    assert GuiController._is_dark_loading_screen(bright) is False
