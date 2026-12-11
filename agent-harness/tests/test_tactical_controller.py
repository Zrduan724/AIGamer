from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.budget import Budget, CancellationToken
from core.events import EventTracer
from core.subloop import run_subloop
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.tactical_controller import TacticalController
from domains.game.controller.tactical_policy import (
    BoxLocateReading,
    ConditionCheckReading,
    JevVisualSensor,
    OpenDirectionReading,
    PopupCheckReading,
    TacticalTaskSpec,
)
from domains.game.domain import create_live_autonomous_game_domain
from domains.game.env.scrcpy_client import ScrcpyFrame
from domains.game.memory.sash_memory import SashMemoryManager
from storage.blob_store import BlobStore
from tools.registry import ToolRegistry
from tools.runtime import ToolRuntime
from models.base import ToolCallRequest


def _textured_frame() -> np.ndarray:
    rng = np.random.default_rng(19)
    base = np.full((1080, 496, 3), 110, dtype=np.uint8)
    for _ in range(280):
        cv2.circle(
            base,
            (int(rng.integers(30, 466)), int(rng.integers(120, 960))),
            int(rng.integers(6, 16)),
            tuple(int(c) for c in rng.integers(50, 230, size=3)),
            -1,
        )
    return base


class _SimScrcpy:
    def __init__(
        self,
        *,
        shift_per_read: tuple[int, int] = (-26, 0),
        popup_on_reads: set[int] | None = None,
        dark_until_read: int = 0,
    ) -> None:
        self.screen_width = 496
        self.screen_height = 1080
        self.shift_per_read = shift_per_read
        self.popup_on_reads = popup_on_reads or set()
        self.dark_until_read = dark_until_read
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []
        self.touches: list[tuple[int, int, int]] = []
        self._reads = 0
        self._base = _textured_frame()

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
        self._reads += 1
        if self._reads <= self.dark_until_read:
            bgr = np.zeros((1080, 496, 3), dtype=np.uint8)
            return ScrcpyFrame(bgr=bgr, width=496, height=1080, timestamp=0.0, frame_index=self._reads)
        if self._reads in self.popup_on_reads:
            bgr = np.full((1080, 496, 3), 18, dtype=np.uint8)
            return ScrcpyFrame(bgr=bgr, width=496, height=1080, timestamp=0.0, frame_index=self._reads)
        sx = self.shift_per_read[0] * self._reads
        sy = self.shift_per_read[1] * self._reads
        shifted = np.roll(np.roll(self._base, sx, axis=1), sy, axis=0)
        return ScrcpyFrame(bgr=shifted.copy() if copy else shifted, width=496, height=1080, timestamp=0.0, frame_index=self._reads)

    def tap(self, x: int, y: int, **_: Any) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **_: Any) -> None:
        self.swipes.append((x1, y1, x2, y2))

    def inject_touch(self, action: int, x: int, y: int, **_: Any) -> None:
        self.touches.append((action, x, y))


class _ScriptedSensor:
    name = "scripted_sensor"

    def __init__(
        self,
        *,
        boxes: list[BoxLocateReading] | None = None,
        popups: list[PopupCheckReading] | None = None,
        conditions: list[ConditionCheckReading] | None = None,
        directions: list[OpenDirectionReading] | None = None,
    ) -> None:
        self._boxes = boxes or [BoxLocateReading(False, 0.1, None, None, 0.0, 0.0, 50)]
        self._popups = popups or [PopupCheckReading(False, 0.02, None, 0.0, 40)]
        self._conditions = conditions or [ConditionCheckReading(False, 0.1, 40)]
        self._directions = directions or [OpenDirectionReading("move_E", 0.85, {"move_E": 0.85}, 40)]
        self.box_calls = 0
        self.popup_calls = 0
        self.cond_calls = 0
        self.dir_calls = 0

    async def locate_box(self, *_: Any, **__: Any) -> BoxLocateReading:
        idx = min(self.box_calls, len(self._boxes) - 1)
        self.box_calls += 1
        return self._boxes[idx]

    async def check_popup(self, *_: Any, **__: Any) -> PopupCheckReading:
        idx = min(self.popup_calls, len(self._popups) - 1)
        self.popup_calls += 1
        return self._popups[idx]

    async def check_condition(self, *_: Any, **__: Any) -> ConditionCheckReading:
        idx = min(self.cond_calls, len(self._conditions) - 1)
        self.cond_calls += 1
        return self._conditions[idx]

    async def pick_open_direction(self, *_: Any, **__: Any) -> OpenDirectionReading:
        idx = min(self.dir_calls, len(self._directions) - 1)
        self.dir_calls += 1
        return self._directions[idx]


# --------------------------------------------------------------------------- #
# 1. Skill 1: walk_to_target (visual servo + inline popup + 2-strike + click-to-move)
# --------------------------------------------------------------------------- #
def test_walk_skill_visual_servos_handles_inline_popup_and_dual_gate_arrives() -> None:
    scrcpy = _SimScrcpy(shift_per_read=(-26, 0), popup_on_reads={3})
    sensor = _ScriptedSensor(
        popups=[
            PopupCheckReading(False, 0.03, None, 0.0, 40),
            PopupCheckReading(True, 0.96, (0.50, 0.86), 0.90, 40),  # step 2 catches dimmed popup
            PopupCheckReading(False, 0.04, None, 0.0, 40),
        ],
        boxes=[
            # Step 1: coin pile visible to the East (0.68, 0.50)
            BoxLocateReading(True, 0.92, (0.62, 0.46, 0.74, 0.54), (0.68, 0.50), 0.88, 0.01, 50),
            # Step 3: avatar arrived right next to target (dist < 42px)
            BoxLocateReading(True, 0.95, (0.48, 0.48, 0.54, 0.52), (0.51, 0.50), 0.91, 0.01, 50),
        ],
        conditions=[ConditionCheckReading(True, 0.92, 45)],
    )
    task = TacticalTaskSpec(
        objective="Collect copper coins",
        target_description="copper coins",
        completion_criteria="coins collected",
        skill="walk_to_target",
        settle_delay_s=0.01,
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=task,
        waypoint_tick_ms=10,
        max_waypoint_ticks=15,
    )
    tracer = EventTracer()
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=tracer,
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=8,
            timeout_seconds=10.0,
        )
    )
    # Step 1: target is far (0.68, 0.50); Step 2: arrives close (0.51, 0.50) -> ever_saw_target_near becomes True
    assert res.status == "success"
    assert ctrl.memory.popups_dismissed == 1
    assert ctrl.memory.subactions_completed >= 1
    assert len(scrcpy.taps) == 1
    assert sensor.cond_calls >= 1
    # Structured Jev I/O & tap_norm metadata emitted on subloop.step for Trace Inspector overlays
    step_events = [e for e in tracer.events if e.type == "subloop.step"]
    assert any(
        isinstance(e.payload.get("metadata", {}).get("jev"), dict)
        and e.payload["metadata"]["jev"]["output"].get("target_box") is not None
        for e in step_events
    )
    assert any(
        isinstance(e.payload.get("metadata", {}).get("decision"), dict)
        and e.payload["metadata"]["decision"].get("tap_norm") == [0.5, 0.86]
        for e in step_events
    )


def test_walk_skill_does_not_exit_early_when_offscreen_target_never_seen_near() -> None:
    """
    Regression guard for Run 20 early-exit bug:
    When searching for an off-screen target (cond_prob=0.10, never seen near avatar),
    walking 1 step and still having `not loc.visible` must NOT falsely trigger `done`.
    """
    scrcpy = _SimScrcpy(shift_per_read=(-25, 0))
    sensor = _ScriptedSensor(
        boxes=[
            BoxLocateReading(False, 0.08, None, None, 0.0, 0.0, 40),
            BoxLocateReading(False, 0.08, None, None, 0.0, 0.0, 40),
            # Found on step 3 right near avatar!
            BoxLocateReading(True, 0.95, (0.48, 0.48, 0.54, 0.52), (0.51, 0.50), 0.90, 0.01, 40),
        ],
        directions=[
            OpenDirectionReading("move_N", 0.85, {"move_N": 0.85}, 40),
            OpenDirectionReading("move_N", 0.85, {"move_N": 0.85}, 40),
        ],
        conditions=[ConditionCheckReading(True, 0.92, 40)],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Walk north to offscreen herb hall",
            target_description="herb hall pad",
            completion_criteria="pad reached",
            skill="walk_to_target",
            settle_delay_s=0.01,
        ),
        waypoint_tick_ms=10,
        max_waypoint_ticks=12,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=6,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "success"
    # Must have kept exploring through steps 1 & 2 instead of exiting falsely after step 1
    assert res.steps == 3
    assert "dual_gate_arrived" in res.reason


def test_walk_skill_dwell_pad_never_false_completes_on_disappearing_spurious_box() -> None:
    """
    Regression guard for sess_80ee7a1da6:
    1) A low-visible_prob (<0.45) box near the avatar must NOT set `ever_saw_target_near` or trigger
       `picked_up_and_gone` in the same step.
    2) Persistent floor pads (`dwell_seconds > 0`, e.g. 药膳师 recruit pad) must NEVER complete via
       `picked_up_and_gone` even if a previously seen box later drops out of view.
    """
    scrcpy = _SimScrcpy(shift_per_read=(-25, 0))
    sensor = _ScriptedSensor(
        boxes=[
            # Step 1: genuinely visible box within 110px (at ~0.58, 0.50 -> ~40px? wait: 0.65 -> ~74px)
            BoxLocateReading(True, 0.85, (0.60, 0.46, 0.70, 0.54), (0.65, 0.50), 0.85, 0.01, 40),
            # Step 2: box temporarily missed (`visible_prob=0.12`) -> still must NOT exit via near_pickup!
            BoxLocateReading(False, 0.12, (0.48, 0.48, 0.54, 0.52), (0.51, 0.50), 0.70, 0.01, 40),
            # Step 3: arrives right on pad (`dist <= 42px`) + cond satisfied
            BoxLocateReading(True, 0.94, (0.48, 0.48, 0.54, 0.52), (0.51, 0.50), 0.92, 0.01, 40),
        ],
        directions=[
            OpenDirectionReading("move_N", 0.85, {"move_N": 0.85}, 40),
        ],
        conditions=[ConditionCheckReading(True, 0.92, 40)],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Stand on 药膳师 recruit pad",
            target_description="药膳师 450 pad",
            completion_criteria="recruit panel opened",
            skill="walk_to_target",
            dwell_seconds=0.05,
            settle_delay_s=0.01,
        ),
        waypoint_tick_ms=10,
        max_waypoint_ticks=12,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=6,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "success"
    assert res.steps == 3
    assert "near_pickup=False" in res.reason


def test_walk_waypoints_executes_polyline_with_popup_guard_without_jev_pathfinding() -> None:
    """
    S2-planned `walk_waypoints` walks the polyline directly at 25 Hz, handles inline popups via S1-A
    `check_popup`, and returns cleanly without calling `locate_box` or `pick_open_direction`.
    """
    scrcpy = _SimScrcpy(shift_per_read=(-25, 0), popup_on_reads={3})
    sensor = _ScriptedSensor(
        popups=[
            PopupCheckReading(False, 0.04, None, 0.0, 40),
            PopupCheckReading(True, 0.94, (0.50, 0.86), 0.90, 40),
            PopupCheckReading(False, 0.04, None, 0.0, 40),
        ],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Walk into 药膳厅 through east doorway",
            target_description="药膳师 pad",
            completion_criteria="arrived on pad",
            skill="walk_waypoints",
            waypoints=[(0.72, 0.50)],
            dwell_seconds=0.02,
            settle_delay_s=0.01,
        ),
        waypoint_tick_ms=10,
        max_waypoint_ticks=15,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=6,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "success"
    assert sensor.box_calls == 0
    assert sensor.dir_calls == 0
    assert ctrl.memory.popups_dismissed == 1


def test_walk_to_target_escalates_fast_when_offscreen_probes_exhausted() -> None:
    """Bounded `max_offscreen_probes` stops blind corridor wandering early and hands back to S2."""
    scrcpy = _SimScrcpy(shift_per_read=(-25, 0))
    sensor = _ScriptedSensor(
        boxes=[BoxLocateReading(False, 0.12, None, None, 0.0, 0.0, 40)],
        directions=[
            OpenDirectionReading("move_N", 0.85, {"move_N": 0.85}, 40),
            OpenDirectionReading("move_S", 0.85, {"move_S": 0.85}, 40),
        ],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Find coins",
            target_description="copper coins",
            completion_criteria="coins collected",
            skill="walk_to_target",
            max_offscreen_probes=1,
            settle_delay_s=0.01,
        ),
        waypoint_tick_ms=10,
        max_waypoint_ticks=10,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=6,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "escalated"
    assert "offscreen_target_not_visible" in res.reason
    assert res.steps == 2


def test_walk_skill_ignores_hud_perimeter_boxes_like_bottom_quest_banner() -> None:
    """
    Regression guard for Run 21:
    When Jev boxes a HUD element on the bottom bar (e.g. quest banner ring at (0.08, 0.87)),
    `walk_to_target` must ignore it as non-walkable UI instead of steering into the south fence
    or falsely triggering `click_to_move_suspected` on a HUD icon.
    """
    scrcpy = _SimScrcpy(shift_per_read=(0, 0))  # zero motion on HUD-bound leg -> must escalate as obstacle, NOT click_to_move_suspected(0.08, 0.87)
    sensor = _ScriptedSensor(
        boxes=[
            BoxLocateReading(True, 0.90, (0.03, 0.83, 0.14, 0.91), (0.08, 0.87), 0.85, 0.01, 40),
        ],
        directions=[
            OpenDirectionReading("move_N", 0.85, {"move_N": 0.85}, 40),
            OpenDirectionReading("move_E", 0.80, {"move_E": 0.80}, 40),
        ],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Walk north into clinic",
            target_description="herb pad",
            completion_criteria="pad reached",
            skill="walk_to_target",
            max_obstacle_strikes=2,
            settle_delay_s=0.01,
        ),
        waypoint_tick_ms=10,
        max_waypoint_ticks=14,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=5,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "escalated"
    assert "click_to_move_suspected" not in res.reason
    assert "two_strike_obstacle_limit" in res.reason
    assert sensor.dir_calls >= 1


def test_walk_skill_does_not_fire_click_to_move_after_real_joystick_progress() -> None:
    """
    Regression guard for Run 22:
    Once joystick movement has already moved the character >= 25px (`subactions_completed >= 1`),
    getting snagged on an obstacle later must escalate as `two_strike_obstacle_limit`, NEVER
    misleading S2 with `click_to_move_suspected`.
    """
    class _MoveThenBlockScrcpy(_SimScrcpy):
        def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
            # First 6 reads move cleanly, then freeze at a wall corner
            if self._reads >= 6:
                self.shift_per_read = (0, 0)
            return super().get_latest_frame(copy=copy)

    scrcpy = _MoveThenBlockScrcpy(shift_per_read=(-30, 0))
    sensor = _ScriptedSensor(
        boxes=[
            BoxLocateReading(True, 0.90, (0.65, 0.25, 0.75, 0.35), (0.70, 0.30), 0.85, 0.01, 40),
        ],
        directions=[
            OpenDirectionReading("move_N", 0.85, {"move_N": 0.85}, 40),
            OpenDirectionReading("move_W", 0.80, {"move_W": 0.80}, 40),
        ],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Walk north to herb hall",
            target_description="herb hall",
            completion_criteria="arrived",
            skill="walk_to_target",
            max_obstacle_strikes=2,
            settle_delay_s=0.01,
        ),
        waypoint_tick_ms=10,
        max_waypoint_ticks=14,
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
    assert "click_to_move_suspected" not in res.reason
    assert "two_strike_obstacle_limit" in res.reason


def test_walk_skill_enforces_two_strike_obstacle_limit() -> None:
    scrcpy = _SimScrcpy(shift_per_read=(0, 0))  # frozen -> always blocked
    sensor = _ScriptedSensor(
        boxes=[BoxLocateReading(False, 0.1, None, None, 0.0, 0.0, 40)],
        directions=[
            OpenDirectionReading("move_N", 0.80, {"move_N": 0.80}, 40),
            OpenDirectionReading("move_E", 0.75, {"move_E": 0.75}, 40),
        ],
    )
    task = TacticalTaskSpec(
        objective="Walk to hidden board",
        target_description="board",
        completion_criteria="at board",
        skill="walk_to_target",
        max_obstacle_strikes=2,
        settle_delay_s=0.01,
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=task,
        waypoint_tick_ms=10,
        max_waypoint_ticks=16,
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
    assert res.status == "escalated"
    assert "two_strike_obstacle_limit" in res.reason
    assert res.steps == 2


def test_walk_skill_detects_click_to_move_screen_after_two_zero_legs() -> None:
    scrcpy = _SimScrcpy(shift_per_read=(0, 0))  # zero optical flow (dark click-to-move exploration grid)
    sensor = _ScriptedSensor(
        boxes=[
            BoxLocateReading(True, 0.90, (0.45, 0.30, 0.55, 0.42), (0.50, 0.36), 0.88, 0.01, 40),
            BoxLocateReading(True, 0.90, (0.45, 0.30, 0.55, 0.42), (0.50, 0.36), 0.88, 0.01, 40),
        ],
    )
    task = TacticalTaskSpec(
        objective="Explore glowing node",
        target_description="glowing node",
        completion_criteria="node reached",
        skill="walk_to_target",
        max_obstacle_strikes=4,
        settle_delay_s=0.01,
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=task,
        waypoint_tick_ms=10,
        max_waypoint_ticks=16,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=6,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "escalated"
    assert "click_to_move_suspected" in res.reason


# --------------------------------------------------------------------------- #
# 2. Skill 2: clear_popups
# --------------------------------------------------------------------------- #
def test_clear_popups_skill_dismisses_sequence_until_clear() -> None:
    scrcpy = _SimScrcpy(shift_per_read=(-10, 0))
    sensor = _ScriptedSensor(
        popups=[
            PopupCheckReading(True, 0.95, (0.50, 0.88), 0.90, 40),
            PopupCheckReading(True, 0.92, (0.50, 0.88), 0.85, 40),
            PopupCheckReading(False, 0.12, None, 0.0, 40),
        ]
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Dismiss story dialogue",
            target_description="dialogue box",
            completion_criteria="dialogue cleared",
            skill="clear_popups",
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
            timeout_seconds=10.0,
        )
    )
    assert res.status == "success"
    assert ctrl.memory.popups_dismissed == 2
    assert len(scrcpy.taps) == 2


# --------------------------------------------------------------------------- #
# 3. Skill 3: scroll_and_tap (stops fast when screen isn't scrollable)
# --------------------------------------------------------------------------- #
def test_scroll_and_tap_finds_item_or_stops_fast_on_static_screen() -> None:
    # 3a. Scroll once -> finds item -> taps -> condition satisfied
    scrcpy = _SimScrcpy(shift_per_read=(0, -35))
    sensor = _ScriptedSensor(
        boxes=[
            BoxLocateReading(False, 0.10, None, None, 0.0, 0.0, 40),
            BoxLocateReading(True, 0.94, (0.20, 0.50, 0.80, 0.60), (0.50, 0.55), 0.89, 0.01, 40),
        ],
        conditions=[ConditionCheckReading(True, 0.91, 40)],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Find clinic idle reward",
            target_description="clinic idle reward arrow",
            completion_criteria="clinic opened",
            skill="scroll_and_tap",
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
            timeout_seconds=10.0,
        )
    )
    assert res.status == "success"
    assert len(scrcpy.swipes) == 1
    assert len(scrcpy.taps) == 1

    # 3b. Non-scrollable static screen -> stops in 2 scrolls
    scrcpy_static = _SimScrcpy(shift_per_read=(0, 0))
    sensor_miss = _ScriptedSensor(boxes=[BoxLocateReading(False, 0.05, None, None, 0.0, 0.0, 40)])
    ctrl2 = TacticalController(
        scrcpy_client=scrcpy_static,  # type: ignore[arg-type]
        policy=sensor_miss,
        task=TacticalTaskSpec(
            objective="Find hidden item",
            target_description="hidden item",
            completion_criteria="opened",
            skill="scroll_and_tap",
            same_action_no_effect_limit=2,
            settle_delay_s=0.01,
        ),
    )
    res2 = asyncio.run(
        run_subloop(
            ctrl2,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=10,
            timeout_seconds=10.0,
        )
    )
    assert res2.status == "escalated"
    assert "scroll_not_scrollable_stopped_fast" in res2.reason
    assert res2.steps == 2


# --------------------------------------------------------------------------- #
# 4. Skill 4: wait_and_collect
# --------------------------------------------------------------------------- #
def test_wait_and_collect_dismisses_victory_popup_and_completes() -> None:
    scrcpy = _SimScrcpy(shift_per_read=(0, 0))
    sensor = _ScriptedSensor(
        conditions=[
            ConditionCheckReading(False, 0.10, 40),
            ConditionCheckReading(True, 0.90, 40),
        ],
        popups=[PopupCheckReading(True, 0.95, (0.50, 0.85), 0.90, 40)],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Wait battle and collect reward",
            target_description="victory",
            completion_criteria="back on town map",
            skill="wait_and_collect",
            settle_delay_s=0.01,
        ),
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=5,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "success"
    assert ctrl.memory.popups_dismissed == 1


def test_wait_and_collect_completes_after_popup_plus_structural_change_even_at_mid_cond() -> None:
    """Reproduces Run 17 Step 28: victory popup dismissed + returned to town, cond_prob=0.52 -> completes cleanly."""
    scrcpy = _SimScrcpy(shift_per_read=(0, 0), dark_until_read=0)
    # Force a structural frame change on step 2 after dismissing popup
    orig_get = scrcpy.get_latest_frame
    def changing_frame(*, copy: bool = True):
        fr = orig_get(copy=copy)
        if scrcpy._reads >= 3:
            fr.bgr[:] = 200
        return fr
    scrcpy.get_latest_frame = changing_frame  # type: ignore[method-assign]

    sensor = _ScriptedSensor(
        conditions=[
            ConditionCheckReading(False, 0.05, 40),
            ConditionCheckReading(False, 0.52, 40),  # relaxed threshold >= 0.50 after popup+transition
        ],
        popups=[PopupCheckReading(True, 0.92, (0.50, 0.85), 0.90, 40)],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Wait battle and return to overworld",
            target_description="victory",
            completion_criteria="rewards collected and back in town",
            skill="wait_and_collect",
            settle_delay_s=0.01,
        ),
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=5,
            timeout_seconds=10.0,
        )
    )
    assert res.status == "success"
    assert "relaxed=True" in ctrl.telemetry[-1].reason


def test_delegate_task_allows_omitting_completion_criteria_when_checks_present() -> None:
    from domains.game.tools.controller_tools import DelegateTaskArgs

    args = DelegateTaskArgs(
        objective="Wait battle",
        target_description="victory",
        completion_checks=["battle finished", "rewards collected"],
        skill="wait_and_collect",
    )
    assert args.completion_criteria == ""


def test_initial_polyline_failure_does_not_burn_obstacle_strike() -> None:
    scrcpy = _SimScrcpy(shift_per_read=(0, 0))
    sensor = _ScriptedSensor(
        boxes=[BoxLocateReading(False, 0.1, None, None, 0.0, 0.0, 40)],
        directions=[OpenDirectionReading("move_S", 0.85, {"move_S": 0.85}, 40)],
    )
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=sensor,
        task=TacticalTaskSpec(
            objective="Walk after panned polyline",
            target_description="nurse pad",
            completion_criteria="upgraded",
            skill="walk_to_target",
            waypoints=[(0.50, 0.50)],
            max_obstacle_strikes=2,
            settle_delay_s=0.01,
        ),
        waypoint_tick_ms=10,
        max_waypoint_ticks=14,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=3,
            timeout_seconds=10.0,
        )
    )
    # Step 1 initial polyline fails (0 strikes), step 2 hits wall (1 strike), step 3 hits wall (2 strikes -> escalate)
    assert res.status == "escalated"
    assert res.steps == 3


# --------------------------------------------------------------------------- #
# 5. First-class `tap_ui` waits out loading screen & updates SASH scene
# --------------------------------------------------------------------------- #
def test_tap_ui_waits_out_loading_screen_and_promotes_scene_milestone(tmp_path: Path) -> None:
    # Reads 1..2 after tap are black loading screens, read 3 returns the bright clinic frame
    scrcpy = _SimScrcpy(dark_until_read=2)

    class _MockJev:
        model = "jev-test"

        async def check_state(self, **_: Any) -> tuple[dict[str, float], int]:
            return {"town_overworld": 0.05, "clinic_indoor": 0.95, "modal_popup": 0.02}, 50

    blobs = BlobStore(tmp_path / "blobs")
    sash = SashMemoryManager(max_upper_milestones=3, max_lower_frames=2)
    dom = create_live_autonomous_game_domain(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        jev_client=_MockJev(),  # type: ignore[arg-type]
        blob_store=blobs,
        profile="last_asylum",
        sash_manager=sash,
    )
    reg = ToolRegistry()
    for t in dom.tools:
        reg.register(t)
    assert reg.get("tap_ui") is not None

    tracer = EventTracer()
    rt = ToolRuntime(reg, tracer)
    state: dict[str, Any] = {}
    res = asyncio.run(
        rt.execute(
            ToolCallRequest(
                id="t1",
                name="tap_ui",
                arguments={"x_norm": 0.72, "y_norm": 0.42, "reason": "enter clinic", "settle_seconds": 0.15},
            ),
            parent_span_id=None,
            cancel=CancellationToken(),
            budget=Budget(),
            session_state=state,
        )
    )
    assert res.ok is True
    assert res.data["scene"] == "clinic_indoor"
    assert res.data["loading_ms"] > 0
    ws = sash.get_state(state)
    assert ws.current_scene == "clinic_indoor"
    assert len(ws.milestones) == 1
    assert ws.milestones[0].trigger == "scene_change"


def test_jev_visual_sensor_parses_narrow_queries() -> None:
    client = JevDecisionClient(api_key="test-key")
    client._post_json_sync = lambda payload: {  # type: ignore[method-assign]
        "answers": {
            "target_visible": {"noul": 0.91},
            "target_is_risky": {"noul": 0.02},
            "target_box": {"confidence": 0.85, "box": {"left": 0.4, "top": 0.5, "right": 0.6, "bottom": 0.7}},
        }
    }
    sensor = JevVisualSensor(client)
    reading = asyncio.run(sensor.locate_box(_textured_frame(), "coin stack"))
    assert reading.visible is True
    assert reading.center_norm == (0.5, 0.6)
    assert reading.confidence == 0.85
