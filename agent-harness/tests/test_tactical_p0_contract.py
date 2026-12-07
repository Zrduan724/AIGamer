from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import run_subloop
from domains.game.controller.jev_client import JevBox, JevDecisionClient, JevTacticalOutput
from domains.game.controller.tactical_controller import TacticalController
from domains.game.controller.tactical_policy import (
    JevTacticalPolicy,
    LocalTaskMemory,
    TacticalDecision,
    TacticalTaskSpec,
)
from domains.game.env.scrcpy_driver import ScrcpyFrame


def _dummy_frame(value: int = 110) -> np.ndarray:
    return np.full((1080, 496, 3), value, dtype=np.uint8)


# --------------------------------------------------------------------------- #
# 1. Goal-level multi-condition completion contract
# --------------------------------------------------------------------------- #
def test_completion_checks_render_all_of_and_any_of() -> None:
    client = JevDecisionClient(api_key="test-key")
    captured: list[dict[str, Any]] = []

    def fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        captured.append(payload)
        return {
            "model": "jev-test",
            "answers": {
                "action": {"choice": "tap_target", "confidence": 0.9},
                "goal_completed": {"noul": 0.1},
                "target_visible": {"noul": 0.9},
                "popup_blocking": {"noul": 0.05},
                "target_is_risky": {"noul": 0.02},
            },
        }

    client._post_json_sync = fake_post  # type: ignore[method-assign]

    checks = ["mill panel is closed", "quest banner shows 3/3", "town overworld visible"]
    client.decide_tactical_sync(
        image_bytes=b"jpg",
        objective="Finish lumber mill dispatch chain",
        target_description="quest banner",
        completion_criteria="quest claimed",
        completion_checks=checks,
        completion_mode="all",
    )
    all_instr = captured[-1]["questions"]["goal_completed"]["instructions"]
    assert "ALL of the following must hold" in all_instr
    for c in checks:
        assert c in all_instr
    assert captured[-1]["state"]["completion_criteria"].startswith("ALL of the following")

    client.decide_tactical_sync(
        image_bytes=b"jpg",
        objective="Reach any valid end state",
        target_description="quest banner",
        completion_criteria="quest claimed",
        completion_checks=["panel closed", "reward claimed"],
        completion_mode="any",
    )
    any_instr = captured[-1]["questions"]["goal_completed"]["instructions"]
    assert "AT LEAST ONE of the following must hold" in any_instr
    assert "panel closed" in any_instr and "reward claimed" in any_instr


def test_single_completion_criteria_still_used_when_checks_empty() -> None:
    client = JevDecisionClient(api_key="test-key")
    captured: list[dict[str, Any]] = []

    client._post_json_sync = lambda payload: captured.append(payload) or {  # type: ignore[method-assign]
        "answers": {
            "action": {"choice": "wait", "confidence": 0.6},
            "goal_completed": {"noul": 0.0},
            "target_visible": {"noul": 0.0},
            "popup_blocking": {"noul": 0.0},
            "target_is_risky": {"noul": 0.0},
        }
    }
    client.decide_tactical_sync(
        image_bytes=b"jpg",
        objective="obj",
        target_description="tgt",
        completion_criteria="legacy single condition",
    )
    assert "legacy single condition" in captured[-1]["questions"]["goal_completed"]["instructions"]


# --------------------------------------------------------------------------- #
# 2. Safe exploration action set
# --------------------------------------------------------------------------- #
def test_allowed_actions_include_safe_recovery_primitives() -> None:
    spec = TacticalTaskSpec(
        objective="escape unfamiliar panel",
        target_description="unknown",
        completion_criteria="panel closed",
    )
    acts = spec.allowed_actions()
    assert "close_panel" in acts and "back" in acts

    no_explore = TacticalTaskSpec(
        objective="escape unfamiliar panel",
        target_description="unknown",
        completion_criteria="panel closed",
        allow_exploration=False,
    )
    acts_no = no_explore.allowed_actions()
    assert "close_panel" not in acts_no and "back" not in acts_no


def test_ui_mode_keeps_movement_out_but_gains_recovery() -> None:
    spec = TacticalTaskSpec(
        objective="menu",
        target_description="button",
        completion_criteria="opened",
        mode="ui",
    )
    acts = spec.allowed_actions()
    assert "walk_to_target" not in acts
    assert "tap_target" in acts
    assert "close_panel" in acts and "back" in acts


# --------------------------------------------------------------------------- #
# 3. Risky target safety gate
# --------------------------------------------------------------------------- #
class _StubJev:
    def __init__(self, output: JevTacticalOutput) -> None:
        self.output = output

    async def decide_tactical(self, **_: Any) -> JevTacticalOutput:
        return self.output


def test_risky_target_is_escalated_instead_of_tapped() -> None:
    policy = JevTacticalPolicy(_StubJev(JevTacticalOutput(  # type: ignore[arg-type]
        action="tap_target",
        action_confidence=0.93,
        target_visible_prob=0.95,
        target_is_risky_prob=0.91,
        target_box=JevBox(left=0.4, top=0.4, right=0.6, bottom=0.5, confidence=0.9),
        decide_ms=90,
    )))
    spec = TacticalTaskSpec(
        objective="tap the shop bundle",
        target_description="limited-time bundle",
        completion_criteria="purchased",
    )
    dec = asyncio.run(policy.decide(_dummy_frame(), spec, LocalTaskMemory()))
    assert dec.kind == "escalate"
    assert "risky_target_blocked" in dec.reason


def test_safe_target_still_taps_normally() -> None:
    policy = JevTacticalPolicy(_StubJev(JevTacticalOutput(  # type: ignore[arg-type]
        action="tap_target",
        action_confidence=0.93,
        target_visible_prob=0.95,
        target_is_risky_prob=0.03,
        target_box=JevBox(left=0.4, top=0.4, right=0.6, bottom=0.5, confidence=0.9),
        decide_ms=90,
    )))
    spec = TacticalTaskSpec(
        objective="open quest banner",
        target_description="quest banner",
        completion_criteria="panel opened",
    )
    dec = asyncio.run(policy.decide(_dummy_frame(), spec, LocalTaskMemory()))
    assert dec.kind == "tap"


# --------------------------------------------------------------------------- #
# 4. Unexpected UI transition -> treat as completion instead of grinding
# --------------------------------------------------------------------------- #
def test_unexpected_ui_transition_completes_when_target_vanishes() -> None:
    policy = JevTacticalPolicy(_StubJev(JevTacticalOutput(  # type: ignore[arg-type]
        action="scroll_down",
        action_confidence=0.42,
        target_visible_prob=0.05,
        goal_completed_prob=0.20,
        popup_blocking_prob=0.10,
        decide_ms=80,
    )))
    memory = LocalTaskMemory()
    memory.subactions_completed = 1
    memory.unexpected_ui_transition = True
    memory.steps_since_structural_change = 1

    spec = TacticalTaskSpec(
        objective="claim quest banner",
        target_description="quest banner",
        completion_criteria="banner claimed",
        mode="ui",
    )
    dec = asyncio.run(policy.decide(_dummy_frame(), spec, memory))
    assert dec.kind == "done"
    assert "ui_transition_completed" in dec.reason


def test_transition_done_rule_skips_when_jev_is_confident_about_next_step() -> None:
    """A freshly opened panel where Jev confidently continues must not be mistaken for completion."""
    policy = JevTacticalPolicy(_StubJev(JevTacticalOutput(  # type: ignore[arg-type]
        action="tap_target",
        action_confidence=0.92,
        target_visible_prob=0.10,
        goal_completed_prob=0.15,
        popup_blocking_prob=0.10,
        target_is_risky_prob=0.0,
        target_box=JevBox(left=0.4, top=0.7, right=0.6, bottom=0.8, confidence=0.9),
        decide_ms=80,
    )))
    memory = LocalTaskMemory()
    memory.subactions_completed = 1
    memory.unexpected_ui_transition = True
    memory.steps_since_structural_change = 1

    spec = TacticalTaskSpec(
        objective="dispatch survivors",
        target_description="dispatch button",
        completion_criteria="dispatched",
        mode="ui",
    )
    dec = asyncio.run(policy.decide(_dummy_frame(), spec, memory))
    assert dec.kind == "tap"


def test_transition_done_rule_requires_a_completed_subaction() -> None:
    policy = JevTacticalPolicy(_StubJev(JevTacticalOutput(  # type: ignore[arg-type]
        action="scroll_down",
        action_confidence=0.42,
        target_visible_prob=0.05,
        goal_completed_prob=0.20,
        popup_blocking_prob=0.10,
        decide_ms=80,
    )))
    memory = LocalTaskMemory()
    memory.subactions_completed = 0
    memory.unexpected_ui_transition = True

    spec = TacticalTaskSpec(
        objective="claim quest banner",
        target_description="quest banner",
        completion_criteria="banner claimed",
    )
    dec = asyncio.run(policy.decide(_dummy_frame(), spec, memory))
    assert dec.kind != "done"


# --------------------------------------------------------------------------- #
# 5. Controller: structural change detection + safe recovery handlers
# --------------------------------------------------------------------------- #
class _TransitionScrcpy:
    """Canvas switches to a completely different image after the first tap."""

    def __init__(self) -> None:
        self.screen_width = 496
        self.screen_height = 1080
        self.taps: list[tuple[int, int]] = []
        self.back_presses = 0
        self._reads = 0
        self._tapped = False

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
        self._reads += 1
        if self._tapped:
            bgr = np.full((1080, 496, 3), 15, dtype=np.uint8)
            bgr[400:700, 100:400] = 220
        else:
            rng = np.random.default_rng(3)
            bgr = np.full((1080, 496, 3), 120, dtype=np.uint8)
            for _ in range(200):
                cv2.circle(
                    bgr,
                    (int(rng.integers(20, 470)), int(rng.integers(100, 980))),
                    int(rng.integers(5, 15)),
                    (200, 90, 40),
                    -1,
                )
        return ScrcpyFrame(bgr=bgr, width=496, height=1080, timestamp=0.0, frame_index=self._reads)

    def tap(self, x: int, y: int, **_: Any) -> None:
        self.taps.append((x, y))
        self._tapped = True

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **_: Any) -> None:
        pass

    def press_back(self) -> None:
        self.back_presses += 1

    def inject_touch(self, action: int, x: int, y: int, **_: Any) -> None:
        pass


class _ScriptedPolicy:
    name = "scripted"

    def __init__(self, decisions: list[TacticalDecision]) -> None:
        self.decisions = decisions
        self.calls = 0

    async def decide(self, *_: Any) -> TacticalDecision:
        idx = min(self.calls, len(self.decisions) - 1)
        self.calls += 1
        return self.decisions[idx]


def test_structural_change_after_tap_flags_unexpected_transition() -> None:
    scrcpy = _TransitionScrcpy()
    policy = _ScriptedPolicy([
        TacticalDecision(kind="tap", tap_norm=(0.5, 0.5), confidence=0.9, reason="open quest"),
        TacticalDecision(kind="wait", confidence=0.5, reason="observe new screen"),
        TacticalDecision(kind="done", confidence=0.95, goal_completed_prob=0.95, reason="done"),
    ])
    task = TacticalTaskSpec(
        objective="open quest panel",
        target_description="quest banner",
        completion_criteria="panel opened",
    )
    ctrl = TacticalController(scrcpy_client=scrcpy, policy=policy, task=task)  # type: ignore[arg-type]

    async def _run() -> Any:
        from core.budget import Budget

        res = await run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=5,
            timeout_seconds=20.0,
            parent_budget=Budget(max_steps=5, max_wall_seconds=20.0),
        )
        return res

    res = asyncio.run(_run())
    assert res.status == "success"
    assert ctrl.memory.structural_changes >= 1
    assert ctrl.memory.unexpected_ui_transition is True


def test_back_action_presses_back_and_respects_recovery_cap() -> None:
    scrcpy = _TransitionScrcpy()
    policy = _ScriptedPolicy([TacticalDecision(kind="back", confidence=0.9, reason="escape panel")] * 10)
    task = TacticalTaskSpec(
        objective="escape unfamiliar panel",
        target_description="unknown panel",
        completion_criteria="back on gameplay",
        max_recovery_actions=2,
    )
    ctrl = TacticalController(scrcpy_client=scrcpy, policy=policy, task=task)  # type: ignore[arg-type]

    async def _run() -> Any:
        from core.budget import Budget

        return await run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=6,
            timeout_seconds=20.0,
            parent_budget=Budget(max_steps=6, max_wall_seconds=20.0),
        )

    res = asyncio.run(_run())
    assert res.status == "escalated"
    assert "recovery_action_cap_reached" in res.reason
    assert scrcpy.back_presses == 2


def test_drag_action_swipes_opposite_to_viewport_pan_direction() -> None:
    """Panning the viewport East (move_E) drags a finger West (x1 > x2)."""
    swipes: list[tuple[int, int, int, int]] = []

    class _SwipeScrcpy(_TransitionScrcpy):
        def swipe(self, x1: int, y1: int, x2: int, y2: int, **_: Any) -> None:
            swipes.append((x1, y1, x2, y2))

    scrcpy = _SwipeScrcpy()
    policy = _ScriptedPolicy([
        TacticalDecision(
            kind="drag",
            confidence=0.9,
            reason="pan east",
            metadata={"drag_direction": "move_E"},
        ),
        TacticalDecision(kind="done", confidence=0.95, goal_completed_prob=0.95, reason="found"),
    ])
    task = TacticalTaskSpec(
        objective="find building to the east",
        target_description="east building",
        completion_criteria="visible",
    )
    ctrl = TacticalController(scrcpy_client=scrcpy, policy=policy, task=task)  # type: ignore[arg-type]

    async def _run() -> Any:
        from core.budget import Budget

        return await run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=5,
            timeout_seconds=20.0,
            parent_budget=Budget(max_steps=5, max_wall_seconds=20.0),
        )

    res = asyncio.run(_run())
    assert res.status == "success"
    assert len(swipes) == 1
    x1, _, x2, _ = swipes[0]
    assert x1 > x2  # finger moved left to pan viewport east


def test_routine_upgrade_objective_bypasses_false_risk_block() -> None:
    policy = JevTacticalPolicy(_StubJev(JevTacticalOutput(  # type: ignore[arg-type]
        action="tap_target",
        action_confidence=0.9,
        target_visible_prob=0.9,
        target_is_risky_prob=0.71,  # false positive on normal building upgrade
        target_box=JevBox(left=0.4, top=0.7, right=0.6, bottom=0.8, confidence=0.9),
        decide_ms=80,
    )))
    spec = TacticalTaskSpec(
        objective="升级4号病房",
        target_description="绿色升级按钮",
        completion_criteria="upgraded",
    )
    dec = asyncio.run(policy.decide(_dummy_frame(), spec, LocalTaskMemory()))
    assert dec.kind == "tap"


# --------------------------------------------------------------------------- #
# 6. Dynamic target_box after step 1 + guide_highlight fallback + circuit breakers
# --------------------------------------------------------------------------- #
def test_jev_target_box_prompt_switches_to_next_step_after_subaction() -> None:
    client = JevDecisionClient(api_key="test-key")
    captured: list[dict[str, Any]] = []
    client._post_json_sync = lambda payload: captured.append(payload) or {  # type: ignore[method-assign]
        "answers": {
            "action": {"choice": "tap_target", "confidence": 0.8},
            "goal_completed": {"noul": 0.05},
            "target_visible": {"noul": 0.9},
            "popup_blocking": {"noul": 0.05},
            "target_is_risky": {"noul": 0.01},
        }
    }

    # Step 0: looks for initial target_description
    client.decide_tactical_sync(
        image_bytes=b"jpg",
        objective="Build Tavern and confirm placement",
        target_description="Tavern card at bottom",
        completion_criteria="Tavern placed",
        tactical_state={"subactions_completed": 0, "structural_changes": 0},
    )
    assert "Tavern card at bottom" in captured[-1]["questions"]["target_box"]["instructions"]
    assert "guide_highlight_box" in captured[-1]["questions"]

    # Step 2 (after 1 sub-action succeeded): switches to next actionable element toward objective
    client.decide_tactical_sync(
        image_bytes=b"jpg",
        objective="Build Tavern and confirm placement",
        target_description="Tavern card at bottom",
        completion_criteria="Tavern placed",
        tactical_state={"subactions_completed": 1, "structural_changes": 1},
    )
    box_q = captured[-1]["questions"]["target_box"]["instructions"]
    assert "SINGLE next UI button" in box_q
    assert "Build Tavern and confirm placement" in box_q


def test_guide_highlight_takes_over_after_two_no_effect_taps() -> None:
    """Reproduces Step 22 tutorial soft-lock: banner tap does nothing twice -> switch to glowing hammer icon."""
    policy = JevTacticalPolicy(_StubJev(JevTacticalOutput(  # type: ignore[arg-type]
        action="tap_target",
        action_confidence=0.90,
        target_visible_prob=0.90,
        target_box=JevBox(left=0.05, top=0.84, right=0.50, bottom=0.90, confidence=0.78),
        guide_highlight_box=JevBox(left=0.04, top=0.78, right=0.12, bottom=0.86, confidence=0.82),
        decide_ms=80,
    )))
    memory = LocalTaskMemory()
    memory.action_no_effect_streak["tap"] = 2
    spec = TacticalTaskSpec(
        objective="Claim quest reward",
        target_description="quest banner",
        completion_criteria="claimed",
        mode="ui",
    )
    dec = asyncio.run(policy.decide(_dummy_frame(), spec, memory))
    assert dec.kind == "tap"
    assert dec.metadata.get("source") == "guide_highlight"
    assert abs(dec.tap_norm[0] - 0.08) < 0.01 and abs(dec.tap_norm[1] - 0.82) < 0.01  # type: ignore[index]


def test_back_guard_blocks_low_confidence_and_checks_foreground_package() -> None:
    # 1. Policy blocks low-confidence back (< 0.60)
    policy = JevTacticalPolicy(_StubJev(JevTacticalOutput(  # type: ignore[arg-type]
        action="back",
        action_confidence=0.45,
        decide_ms=60,
    )))
    spec = TacticalTaskSpec(objective="obj", target_description="tgt", completion_criteria="done")
    dec = asyncio.run(policy.decide(_dummy_frame(), spec, LocalTaskMemory()))
    assert dec.kind == "escalate"
    assert "back_guarded" in dec.reason

    # 2. Controller escalates immediately if foreground leaves target app package after back
    class _LeftAppScrcpy(_TransitionScrcpy):
        def get_foreground_package(self) -> str:
            return "com.huawei.android.launcher"

    scrcpy = _LeftAppScrcpy()
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=_ScriptedPolicy([TacticalDecision(kind="back", confidence=0.9, reason="try_back")]),
        task=TacticalTaskSpec(
            objective="obj",
            target_description="tgt",
            completion_criteria="done",
            app_package_name="com.phs.global",
            settle_delay_s=0.01,
        ),
    )

    async def _run() -> Any:
        from core.budget import Budget

        return await run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=4,
            timeout_seconds=10.0,
            parent_budget=Budget(max_steps=4, max_wall_seconds=10.0),
        )

    res = asyncio.run(_run())
    assert res.status == "escalated"
    assert "left_target_app_after_back" in res.reason


def test_scroll_no_effect_disables_scrolling_after_two_attempts() -> None:
    """Reproduces Step 2: scrolling a non-scrollable overworld map disables scroll after 2 attempts."""
    scrcpy = _TransitionScrcpy()
    # Keep canvas completely static so scroll_down has MAD=0
    scrcpy._tapped = True
    policy = _ScriptedPolicy([
        TacticalDecision(kind="scroll_down", confidence=0.5, reason="try_scroll"),
        TacticalDecision(kind="scroll_down", confidence=0.5, reason="try_scroll"),
        TacticalDecision(kind="wait", confidence=0.8, reason="fallback"),
    ])
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=policy,
        task=TacticalTaskSpec(
            objective="obj",
            target_description="tgt",
            completion_criteria="done",
            same_action_no_effect_limit=2,
            settle_delay_s=0.01,
        ),
    )

    async def _run() -> Any:
        from core.budget import Budget

        return await run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=3,
            timeout_seconds=10.0,
            parent_budget=Budget(max_steps=3, max_wall_seconds=10.0),
        )

    asyncio.run(_run())
    disabled = ctrl.memory.active_disabled_actions()
    assert "scroll_down" in disabled and "scroll_up" in disabled


def test_stale_coord_hint_dropped_and_start_screen_refreshed_on_scene_change() -> None:
    # 1. Step 1 keeps coordinate hint; step 2 (after subaction or structural change) drops stale "(0.28, 0.90)" hint
    client = JevDecisionClient(api_key="test-key")
    captured: list[dict[str, Any]] = []
    client._post_json_sync = lambda payload: captured.append(payload) or {  # type: ignore[method-assign]
        "answers": {
            "action": {"choice": "tap_target", "confidence": 0.85},
            "goal_completed": {"noul": 0.05},
            "target_visible": {"noul": 0.9},
            "popup_blocking": {"noul": 0.05},
            "target_is_risky": {"noul": 0.01},
        }
    }
    client.decide_tactical_sync(
        image_bytes=b"jpg",
        objective="Build Tavern and confirm placement",
        target_description="Tavern icon",
        completion_criteria="Tavern placed",
        hint="Tap (0.28, 0.90) then confirm.",
        tactical_state={"subactions_completed": 0, "structural_changes": 0},
    )
    assert "hint" in captured[-1]["state"]

    client.decide_tactical_sync(
        image_bytes=b"jpg",
        objective="Build Tavern and confirm placement",
        target_description="Tavern icon",
        completion_criteria="Tavern placed",
        hint="Tap (0.28, 0.90) then confirm.",
        tactical_state={"subactions_completed": 1, "structural_changes": 1},
    )
    assert "hint" not in captured[-1]["state"]

    # 2. Controller refreshes start_frame_jpeg when a structural change happens
    scrcpy = _TransitionScrcpy()
    policy = _ScriptedPolicy([
        TacticalDecision(kind="tap", tap_norm=(0.5, 0.5), confidence=0.9, reason="tap_1"),
        TacticalDecision(kind="wait", confidence=0.7, reason="observe_new_scene"),
        TacticalDecision(kind="done", confidence=0.95, goal_completed_prob=0.95, reason="done"),
    ])
    ctrl = TacticalController(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        policy=policy,
        task=TacticalTaskSpec(objective="obj", target_description="tgt", completion_criteria="done"),
    )

    async def _run() -> Any:
        from core.budget import Budget

        # Capture step-1 start frame right after step 1
        out1 = await ctrl.step(1, tracer=EventTracer(), parent_span_id="s", cancel=CancellationToken())
        first_start_bytes = ctrl.memory.start_frame_jpeg
        await ctrl.step(2, tracer=EventTracer(), parent_span_id="s", cancel=CancellationToken())
        second_start_bytes = ctrl.memory.start_frame_jpeg
        return out1, first_start_bytes, second_start_bytes

    _, b1, b2 = asyncio.run(_run())
    assert b1 is not None and b2 is not None
    assert b1 != b2
