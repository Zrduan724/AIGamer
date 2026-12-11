from __future__ import annotations

import asyncio
from typing import Any

from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.tactical_policy import (
    JevVisualSensor,
    TacticalTaskSpec,
    format_completion_criteria,
)
from tests.test_tactical_controller import _textured_frame


def test_format_completion_criteria_all_and_any() -> None:
    text_all = format_completion_criteria(
        "fallback",
        ["mill panel is closed", "quest banner shows 3/3", "town overworld visible"],
        "all",
    )
    assert "ALL of the following must hold" in text_all
    assert " AND " in text_all

    text_any = format_completion_criteria(
        "fallback",
        ["panel closed", "reward claimed"],
        "any",
    )
    assert "AT LEAST ONE of the following must hold" in text_any
    assert " OR " in text_any

    assert format_completion_criteria("legacy single", [], "all") == "legacy single"


def test_skill_resolution_maps_modes_and_explicit_skills() -> None:
    assert (
        TacticalTaskSpec(
            objective="Walk to coins",
            target_description="coins",
            completion_criteria="collected",
            mode="spatial",
        ).resolved_skill()
        == "walk_to_target"
    )
    assert (
        TacticalTaskSpec(
            objective="Walk up corridor",
            target_description="corridor",
            completion_criteria="at upper hall",
            waypoints=[(0.52, 0.25)],
        ).resolved_skill()
        == "walk_waypoints"
    )
    assert (
        TacticalTaskSpec(
            objective="Dismiss all dialogue boxes",
            target_description="dialogue",
            completion_criteria="cleared",
            mode="ui",
        ).resolved_skill()
        == "clear_popups"
    )
    assert (
        TacticalTaskSpec(
            objective="滚动列表找建筑工棚",
            target_description="建筑工棚",
            completion_criteria="opened",
            mode="ui",
        ).resolved_skill()
        == "scroll_and_tap"
    )
    assert (
        TacticalTaskSpec(
            objective="Wait combat to finish and claim victory",
            target_description="victory",
            completion_criteria="back in town",
            mode="auto",
        ).resolved_skill()
        == "wait_and_collect"
    )
    assert (
        TacticalTaskSpec(
            objective="Explicit override",
            target_description="x",
            completion_criteria="y",
            skill="scroll_and_tap",
            mode="spatial",
        ).resolved_skill()
        == "scroll_and_tap"
    )


def test_jev_client_narrow_sensor_operators() -> None:
    client = JevDecisionClient(api_key="test-key")
    captured: list[dict[str, Any]] = []

    def fake_post(payload: dict[str, Any]) -> dict[str, Any]:
        captured.append(payload)
        qkeys = set(payload["questions"].keys())
        if "target_box" in qkeys:
            return {
                "answers": {
                    "target_visible": {"noul": 0.92},
                    "target_is_risky": {"noul": 0.03},
                    "target_box": {
                        "confidence": 0.87,
                        "box": {"left": 0.4, "top": 0.5, "right": 0.6, "bottom": 0.7},
                    },
                }
            }
        if "popup_blocking" in qkeys:
            return {
                "answers": {
                    "popup_blocking": {"noul": 0.94},
                    "popup_close_box": {
                        "confidence": 0.81,
                        "box": {"left": 0.45, "top": 0.82, "right": 0.55, "bottom": 0.90},
                    },
                }
            }
        if "goal_completed" in qkeys:
            return {"answers": {"goal_completed": {"noul": 0.88}}}
        return {
            "answers": {
                "direction": {
                    "choice": "move_E",
                    "confidence": 0.83,
                    "probabilities": {"move_E": 0.83, "move_S": 0.17},
                }
            }
        }

    client._post_json_sync = fake_post  # type: ignore[method-assign]
    sensor = JevVisualSensor(client)
    frame = _textured_frame()

    loc = asyncio.run(sensor.locate_box(frame, "coin stack"))
    assert loc.visible is True and loc.center_norm == (0.5, 0.6)
    assert len(captured[-1]["questions"]) == 3

    pop = asyncio.run(sensor.check_popup(frame, popup_examples_hint="reward", popup_close_hint="X"))
    assert pop.blocking is True and pop.close_center_norm == (0.5, 0.86)
    assert len(captured[-1]["questions"]) == 2

    cond = asyncio.run(sensor.check_condition(frame, "coins gone", start_jpeg=b"prev"))
    assert cond.satisfied is True and cond.prob == 0.88
    assert "frame-start" in captured[-1]["assets"]

    od = asyncio.run(
        sensor.pick_open_direction(
            frame,
            objective="walk east",
            avatar_norm=(0.5, 0.5),
            blocked_directions=["move_N"],
        )
    )
    assert od.direction == "move_E"
    assert len(captured[-1]["questions"]) == 1
