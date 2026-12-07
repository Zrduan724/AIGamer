from __future__ import annotations

import asyncio
from typing import Any

import cv2
import numpy as np

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import run_subloop
from domains.game.controller.jev_client import JevBox, JevTacticalOutput
from domains.game.controller.tactical_controller import TacticalController
from domains.game.controller.tactical_policy import (
    JevTacticalPolicy,
    LocalTaskMemory,
    TacticalDecision,
    TacticalPolicy,
    TacticalTaskSpec,
)
from domains.game.env.scrcpy_driver import ScrcpyFrame


class _FakeScrcpy:
    """Simulated scrcpy supporting textured scrolling, dimmed popup frames, and touch recording."""

    def __init__(self, *, shift_per_read: tuple[int, int] = (-25, 0), popup_on_reads: set[int] | None = None) -> None:
        self.screen_width = 496
        self.screen_height = 1080
        self.shift_per_read = shift_per_read
        self.popup_on_reads = popup_on_reads or set()
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []
        self.touches: list[tuple[int, int, int]] = []
        self._reads = 0

        rng = np.random.default_rng(19)
        base = np.full((1080, 496, 3), 110, dtype=np.uint8)
        for _ in range(280):
            x = int(rng.integers(30, 466))
            y = int(rng.integers(120, 960))
            r = int(rng.integers(6, 16))
            col = tuple(int(c) for c in rng.integers(50, 230, size=3))
            cv2.circle(base, (x, y), r, col, -1)
        self._base = base

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
        self._reads += 1
        if self._reads in self.popup_on_reads:
            bgr = np.full((1080, 496, 3), 18, dtype=np.uint8)
            return ScrcpyFrame(bgr=bgr, width=496, height=1080, timestamp=0.0, frame_index=self._reads)
        sx = self.shift_per_read[0] * self._reads
        sy = self.shift_per_read[1] * self._reads
        shifted = np.roll(np.roll(self._base, sx, axis=1), sy, axis=0)
        return ScrcpyFrame(
            bgr=shifted.copy() if copy else shifted,
            width=496,
            height=1080,
            timestamp=0.0,
            frame_index=self._reads,
        )

    def tap(self, x: int, y: int, **_: Any) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **_: Any) -> None:
        self.swipes.append((x1, y1, x2, y2))

    def inject_touch(self, action: int, x: int, y: int, **_: Any) -> None:
        self.touches.append((action, x, y))


class _ScriptedJevClient:
    def __init__(self, outputs: list[JevTacticalOutput]) -> None:
        self.outputs = outputs
        self.calls: list[dict[str, Any]] = []

    async def decide_tactical(self, **kwargs: Any) -> JevTacticalOutput:
        self.calls.append(kwargs)
        idx = min(len(self.calls) - 1, len(self.outputs) - 1)
        return self.outputs[idx]


def test_tactical_controller_collects_walk_dismisses_inline_popup_and_finishes() -> None:
    """
    End-to-end S1-A + S1-B loop:
      Step 1: Jev sees coin pile -> walk_polyline -> S1-B walks and gets interrupted by dimmed popup
      Step 2: S1-A sees popup -> dismiss_popup inline (no S2 interruption!)
      Step 3: Jev sees next coin pile -> walk_polyline completes cleanly
      Step 4: Jev verifies goal_completed_prob=0.92 -> returns success to System Two
    """
    # Read 1: TacticalController step 1 frame
    # Read 2: Waypoint start_motion baseline
    # Read 3: Waypoint tick 1 -> dimmed popup interrupt!
    scrcpy = _FakeScrcpy(shift_per_read=(-26, 0), popup_on_reads={3})
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="walk_to_target",
                action_confidence=0.90,
                target_visible_prob=0.92,
                goal_completed_prob=0.10,
                popup_blocking_prob=0.05,
                target_box=JevBox(left=0.62, top=0.46, right=0.72, bottom=0.54, confidence=0.88),
                decide_ms=120,
            ),
            JevTacticalOutput(
                action="dismiss_popup",
                action_confidence=0.94,
                popup_blocking_prob=0.95,
                goal_completed_prob=0.12,
                popup_close_box=JevBox(left=0.42, top=0.80, right=0.58, bottom=0.90, confidence=0.90),
                decide_ms=110,
            ),
            JevTacticalOutput(
                action="walk_to_target",
                action_confidence=0.91,
                target_visible_prob=0.90,
                goal_completed_prob=0.20,
                popup_blocking_prob=0.04,
                target_box=JevBox(left=0.60, top=0.47, right=0.68, bottom=0.53, confidence=0.86),
                decide_ms=115,
            ),
            JevTacticalOutput(
                action="done",
                action_confidence=0.95,
                goal_completed_prob=0.93,
                target_visible_prob=0.08,
                popup_blocking_prob=0.03,
                decide_ms=105,
            ),
        ]
    )

    policy = JevTacticalPolicy(jev)  # type: ignore[arg-type]
    task = TacticalTaskSpec(
        objective="Collect all visible copper coin stacks in clinic",
        target_description="stacked brown copper coins on floor",
        completion_criteria="No copper coin piles remain visible on the floor",
        settle_delay_s=0.02,
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=policy,
        task=task,
        waypoint_tick_ms=12,
    )

    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=10,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "success"
    assert ctrl.memory.popups_dismissed == 1
    assert ctrl.memory.subactions_completed >= 1
    assert len(scrcpy.taps) == 1  # Popup dismissed inline without waking System Two


def test_jev_policy_proactively_overrides_low_confidence_escalate_with_unblocked_explore() -> None:
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="escalate",
                action_confidence=0.45,  # below proactive threshold 0.78
                explore_direction="move_E",
                explore_direction_confidence=0.62,
                explore_direction_probabilities={"move_E": 0.62, "move_S": 0.28},
                target_visible_prob=0.10,
                goal_completed_prob=0.05,
                popup_blocking_prob=0.02,
                decide_ms=95,
            )
        ]
    )
    policy = JevTacticalPolicy(jev)  # type: ignore[arg-type]
    task = TacticalTaskSpec(
        objective="Find recruitment board",
        target_description="wooden recruitment board",
        completion_criteria="Standing near recruitment board",
        mode="spatial",
    )
    mem = LocalTaskMemory(steps_taken=2)
    mem.blocked_directions["move_E"] = 6  # move_E recently blocked -> must pick move_S instead!

    frame = np.full((1080, 496, 3), 100, dtype=np.uint8)
    dec = asyncio.run(policy.decide(frame, task, mem))
    assert dec.kind == "walk_polyline"
    assert dec.metadata.get("direction") == "move_S"


def test_tactical_controller_accepts_any_custom_pluggable_policy() -> None:
    """Verify Option C extensibility: a custom (e.g. Fast VLM) TacticalPolicy plugs in cleanly."""

    class _CustomFastPolicy:
        name = "mock_fast_vlm_policy"

        def __init__(self) -> None:
            self.calls = 0

        async def decide(
            self, frame_bgr: np.ndarray, task: TacticalTaskSpec, memory: LocalTaskMemory
        ) -> TacticalDecision:
            self.calls += 1
            if self.calls == 1:
                return TacticalDecision(kind="tap", tap_norm=(0.50, 0.50), confidence=0.95, reason="tap_icon")
            return TacticalDecision(kind="done", confidence=0.98, goal_completed_prob=0.98, reason="opened")

    custom = _CustomFastPolicy()
    assert isinstance(custom, TacticalPolicy)

    scrcpy = _FakeScrcpy(shift_per_read=(0, 0))
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=custom,
        task=TacticalTaskSpec(
            objective="Open clinic",
            target_description="medical bubble",
            completion_criteria="Clinic open",
            mode="ui",
            settle_delay_s=0.01,
        ),
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=6,
            timeout_seconds=5.0,
        )
    )
    assert res.status == "success"
    assert len(scrcpy.taps) == 1
    assert ctrl.telemetry[0].policy == "mock_fast_vlm_policy"


def test_tactical_controller_escalates_on_persistent_obstacle_blocks() -> None:
    """When every direction stays blocked past max_consecutive_stalls, S1 cleanly escalates to S2."""
    scrcpy = _FakeScrcpy(shift_per_read=(0, 0))  # completely frozen canvas -> always blocked
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="walk_to_target",
                action_confidence=0.88,
                target_visible_prob=0.90,
                goal_completed_prob=0.05,
                popup_blocking_prob=0.02,
                target_box=JevBox(left=0.76, top=0.46, right=0.84, bottom=0.54, confidence=0.85),
                decide_ms=80,
            )
        ]
    )
    task = TacticalTaskSpec(
        objective="Walk through locked gate",
        target_description="chest behind gate",
        completion_criteria="Reached chest",
        mode="spatial",
        max_consecutive_stalls=2,
        settle_delay_s=0.01,
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=JevTacticalPolicy(jev),  # type: ignore[arg-type]
        task=task,
        waypoint_tick_ms=10,
        max_waypoint_ticks=18,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=8,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "escalated"
    assert "stalled" in res.reason
    assert len(ctrl.memory.active_blocked_directions()) >= 1


def test_dark_loading_screen_detector() -> None:
    dark = np.zeros((1080, 496, 3), dtype=np.uint8)
    bright = np.full((1080, 496, 3), 120, dtype=np.uint8)
    assert TacticalController._is_dark_loading_screen(dark) is True
    assert TacticalController._is_dark_loading_screen(bright) is False


def test_jev_policy_splits_clean_compass_and_start_frames() -> None:
    """Verify Jev receives separate clean screen, start_screen (step>1), and compass_screen centered on avatar."""
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="explore_direction",
                action_confidence=0.80,
                explore_direction="move_N",
                explore_direction_confidence=0.85,
                explore_direction_probabilities={"move_N": 0.85},
                decide_ms=90,
            ),
            JevTacticalOutput(
                action="done",
                action_confidence=0.92,
                goal_completed_prob=0.95,
                decide_ms=85,
            ),
        ]
    )
    policy = JevTacticalPolicy(jev)  # type: ignore[arg-type]
    task = TacticalTaskSpec(
        objective="Walk to coins",
        target_description="copper coins at (0.65, 0.40)",
        completion_criteria="Coins disappeared compared to start",
        mode="spatial",
        hint="Walk north to (0.65, 0.40)",
        avatar_center_norm=(0.80, 0.50),
    )
    frame = np.full((1080, 496, 3), 110, dtype=np.uint8)
    mem = LocalTaskMemory(steps_taken=1, start_frame_jpeg=b"\xff\xd8start_bytes")

    # Step 1: compass_image is separate from clean image_bytes; start_image omitted on step 1
    asyncio.run(policy.decide(frame, task, mem))
    c1 = jev.calls[0]
    assert c1["compass_image"] is not None
    assert c1["compass_image"][0] != c1["image_bytes"]
    assert c1["start_image"] is None

    # Step 2: start_image is now provided for before/after delta verification
    mem.steps_taken = 2
    asyncio.run(policy.decide(frame, task, mem))
    c2 = jev.calls[1]
    assert c2["start_image"] == (b"\xff\xd8start_bytes", "jpg")
    assert c2["compass_image"] is not None


def test_tactical_controller_blocks_intended_explore_direction_on_wall_hit() -> None:
    """When move_SW hits a wall whose optical-flow angle rounds to move_S, BOTH move_S and move_SW are blocked."""
    scrcpy = _FakeScrcpy(shift_per_read=(0, 0))
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="explore_direction",
                action_confidence=0.85,
                explore_direction="move_SW",
                explore_direction_confidence=0.88,
                explore_direction_probabilities={"move_SW": 0.88, "move_W": 0.12},
                decide_ms=70,
            )
        ]
    )
    task = TacticalTaskSpec(
        objective="Reach recruitment board",
        target_description="recruitment board",
        completion_criteria="Standing at board",
        mode="spatial",
        max_consecutive_stalls=3,
        settle_delay_s=0.01,
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=JevTacticalPolicy(jev),  # type: ignore[arg-type]
        task=task,
        waypoint_tick_ms=10,
        max_waypoint_ticks=18,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=1,
            timeout_seconds=5.0,
        )
    )
    assert res.steps == 1
    assert "move_SW" in ctrl.memory.active_blocked_directions()
    assert ctrl.memory.last_step_moved is False


def test_jev_policy_ui_mode_prioritizes_visible_target_over_popup_blocking() -> None:
    """In UI mode, an open desired panel (high popup_blocking_prob) must tap the requested target button first."""
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="dismiss_popup",
                action_confidence=0.78,
                target_visible_prob=0.82,
                goal_completed_prob=0.10,
                popup_blocking_prob=0.94,
                target_box=JevBox(left=0.68, top=0.52, right=0.86, bottom=0.58, confidence=0.85),
                popup_close_box=JevBox(left=0.88, top=0.12, right=0.96, bottom=0.18, confidence=0.90),
                decide_ms=90,
            )
        ]
    )
    policy = JevTacticalPolicy(jev)  # type: ignore[arg-type]
    task = TacticalTaskSpec(
        objective="Tap 前往 button in Star panel",
        target_description="green 前往 button",
        completion_criteria="Star panel closed and map focused on target",
        mode="ui",
    )
    frame = np.full((1080, 496, 3), 120, dtype=np.uint8)
    dec = asyncio.run(policy.decide(frame, task, LocalTaskMemory(steps_taken=1)))
    assert dec.kind == "tap"
    assert dec.tap_norm == (0.77, 0.55)
    assert "jev_ui_target_priority_tap" in dec.reason


def test_jev_policy_ui_mode_allows_done_when_desired_modal_opens() -> None:
    """Opening a requested UI panel raises popup_blocking_prob; act=done after subaction must complete, not dismiss."""
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="done",
                action_confidence=0.79,
                target_visible_prob=0.20,
                goal_completed_prob=0.45,
                popup_blocking_prob=0.84,
                popup_close_box=JevBox(left=0.88, top=0.12, right=0.96, bottom=0.18, confidence=0.88),
                decide_ms=85,
            )
        ]
    )
    policy = JevTacticalPolicy(jev)  # type: ignore[arg-type]
    task = TacticalTaskSpec(
        objective="Open Star panel",
        target_description="Star icon on left HUD",
        completion_criteria="Star panel is open",
        mode="ui",
    )
    mem = LocalTaskMemory(steps_taken=2, subactions_completed=1)
    frame = np.full((1080, 496, 3), 120, dtype=np.uint8)
    dec = asyncio.run(policy.decide(frame, task, mem))
    assert dec.kind == "done"


def test_tactical_controller_already_at_waypoint_dwells_instead_of_stalling() -> None:
    """Standing directly on a floor trigger pad (already_at_waypoint) must dwell cleanly without stalling."""
    scrcpy = _FakeScrcpy(shift_per_read=(0, 0))
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="walk_to_target",
                action_confidence=0.90,
                target_visible_prob=0.92,
                goal_completed_prob=0.15,
                popup_blocking_prob=0.04,
                target_box=JevBox(left=0.46, top=0.46, right=0.54, bottom=0.54, confidence=0.90),
                decide_ms=70,
            ),
            JevTacticalOutput(
                action="done",
                action_confidence=0.94,
                goal_completed_prob=0.92,
                target_visible_prob=0.10,
                popup_blocking_prob=0.03,
                decide_ms=65,
            ),
        ]
    )
    task = TacticalTaskSpec(
        objective="Stand on recruitment pad to trigger recruitment",
        target_description="glowing floor pad",
        completion_criteria="Recruitment panel opened or survivor recruited",
        mode="spatial",
        dwell_seconds=0.05,
        settle_delay_s=0.01,
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=JevTacticalPolicy(jev),  # type: ignore[arg-type]
        task=task,
        waypoint_tick_ms=10,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=4,
            timeout_seconds=5.0,
        )
    )
    assert res.status == "success"
    assert ctrl.memory.consecutive_stalls == 0
    assert ctrl.memory.subactions_completed >= 1


def test_tactical_controller_resets_offcenter_avatar_norm_after_walking() -> None:
    """After walking >= 60px from a map corner, off-center avatar_center_norm resets to (0.50, 0.50)."""
    scrcpy = _FakeScrcpy(shift_per_read=(25, 0))  # walking West -> background shifts East (+x)
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="done",
                action_confidence=0.95,
                goal_completed_prob=0.95,
                decide_ms=60,
            )
        ]
    )
    task = TacticalTaskSpec(
        objective="Walk from corner to clinic center",
        target_description="clinic center",
        completion_criteria="Reached center",
        mode="spatial",
        waypoints=[(0.50, 0.22)],
        avatar_center_norm=(0.88, 0.22),
        dwell_seconds=0.02,
        settle_delay_s=0.01,
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=JevTacticalPolicy(jev),  # type: ignore[arg-type]
        task=task,
        waypoint_tick_ms=10,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=4,
            timeout_seconds=5.0,
        )
    )
    assert res.status == "success"
    assert ctrl.task.avatar_center_norm == (0.50, 0.50)


def test_tactical_controller_ui_mode_ignores_accidental_waypoints() -> None:
    """In mode='ui', accidentally supplied waypoints must not trigger a joystick walk."""
    scrcpy = _FakeScrcpy(shift_per_read=(0, 0))
    jev = _ScriptedJevClient(
        [
            JevTacticalOutput(
                action="tap_target",
                action_confidence=0.92,
                target_visible_prob=0.95,
                goal_completed_prob=0.10,
                popup_blocking_prob=0.05,
                target_box=JevBox(left=0.45, top=0.75, right=0.55, bottom=0.82, confidence=0.92),
                decide_ms=60,
            ),
            JevTacticalOutput(
                action="done",
                action_confidence=0.95,
                goal_completed_prob=0.95,
                decide_ms=55,
            ),
        ]
    )
    task = TacticalTaskSpec(
        objective="Tap confirm button",
        target_description="yellow confirm button",
        completion_criteria="Dialog closed",
        mode="ui",
        waypoints=[(0.50, 0.78)],
        settle_delay_s=0.01,
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=JevTacticalPolicy(jev),  # type: ignore[arg-type]
        task=task,
        waypoint_tick_ms=10,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=4,
            timeout_seconds=5.0,
        )
    )
    assert res.status == "success"
    assert len(scrcpy.touches) == 0  # Zero joystick touch drags!
    assert len(scrcpy.taps) == 1


