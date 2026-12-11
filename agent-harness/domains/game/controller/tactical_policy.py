from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import cv2
import numpy as np

from domains.game.controller.jev_client import DIRECTION_TO_DEG, JevDecisionClient
from domains.game.perception.motion import render_compass_overlay


SkillKind = Literal[
    "navigate_to_target",
    "walk_waypoints",
    "walk_to_target",
    "clear_popups",
    "scroll_and_tap",
    "wait_and_collect",
]


def encode_frame_jpeg(bgr: np.ndarray, *, resize_width: int = 480, jpeg_quality: int = 80) -> bytes:
    """Fast JPEG encoder preserving aspect ratio for low-latency System One visual inference."""
    h, w = bgr.shape[:2]
    if resize_width > 0 and w != resize_width:
        scale = resize_width / float(w)
        img = cv2.resize(bgr, (resize_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        img = bgr
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("Failed to encode frame to JPEG.")
    return enc.tobytes()


@dataclass
class TacticalTaskSpec:
    """
    Task-level contract delegated from System Two to System One (`TacticalController`).

    `skill` selects one of six deterministic code-driven state machines:
      - `navigate_to_target`: autonomous 2D Spatial SLAM + A* obstacle-detour navigation to an off-screen world target (or target delta)
      - `walk_waypoints`: S2-planned screen-space polyline execution (25 Hz joystick + wall-slide + inline popup guard, NO Jev blind pathfinding)
      - `walk_to_target`: optical-flow polyline + visual-servo locking onto visible pickups + bounded 1-probe fallback + dual arrival gate
      - `clear_popups`: code loop dismissing consecutive modal popups/dialogues until screen is clear
      - `scroll_and_tap`: scroll list until target appears, tap target box, stop fast if non-scrollable
      - `wait_and_collect`: poll transition/combat until condition holds, dismissing inline reward popups

    Legacy `mode` ("auto" | "spatial" | "ui") remains accepted for backwards compatibility and
    maps cleanly to the matching `skill` when `skill` is omitted.
    """

    objective: str
    target_description: str
    completion_criteria: str
    completion_checks: list[str] = field(default_factory=list)
    completion_mode: Literal["all", "any"] = "all"
    skill: SkillKind | None = None
    mode: Literal["auto", "spatial", "ui"] = "auto"
    hint: str = ""
    waypoints: list[tuple[float, float]] = field(default_factory=list)
    target_world_delta_px: tuple[float, float] | None = None
    target_landmark: str | None = None
    dwell_seconds: float = 0.0
    avatar_center_norm: tuple[float, float] = (0.50, 0.50)
    anchor_norm: tuple[float, float] = (0.50, 0.70)
    radius_norm: float = 0.14
    scroll_region_norm: tuple[float, float, float, float] = (0.12, 0.25, 0.55, 0.72)
    auto_dismiss_popups: bool = True
    allow_risky_targets: bool = False
    popup_examples_hint: str = "reward overlays, confirmation dialogs, notices, or story dialogues"
    popup_close_hint: str = (
        "the primary claim/confirm/close button (such as 'Confirm', 'Claim', 'OK', 'X', or tap-to-continue area)"
    )
    done_prob_threshold: float = 0.75
    popup_prob_threshold: float = 0.72
    min_box_confidence: float = 0.24
    # Stricter threshold for visual-servo box locking in walk_to_target to reject spurious walls/coins
    min_walk_box_visible_prob: float = 0.65
    min_walk_box_confidence: float = 0.42
    # 2-Strike Rule for spatial obstacle detours: try at most 2 local reroutes before returning to S2
    max_obstacle_strikes: int = 2
    max_offscreen_probes: int = 2
    max_popup_dismissals: int = 60
    max_scroll_attempts: int = 12
    same_action_no_effect_limit: int = 2
    structural_change_mad: float = 24.0
    explore_step_norm: float = 0.24
    resize_width: int = 480
    jpeg_quality: int = 80
    settle_delay_s: float = 0.55

    def resolved_skill(self) -> SkillKind:
        if self.skill is not None:
            return self.skill
        text = f"{self.objective} {self.target_description} {self.completion_criteria} {self.hint}".lower()
        if any(kw in text for kw in ("scroll", "滚动", "滑动查找", "下拉", "列表", "菜单中找")):
            return "scroll_and_tap"
        if any(kw in text for kw in ("dialog", "dialogue", "对话", "popup", "弹窗", "剧情", "奖励", "关闭所有")):
            if self.mode == "ui":
                return "clear_popups"
        if any(kw in text for kw in ("battle", "combat", "战斗", "攻击", "动画", "倒计时", "等待")):
            return "wait_and_collect"
        if self.mode == "ui":
            return "clear_popups"
        if self.target_landmark or self.target_world_delta_px is not None:
            return "navigate_to_target"
        if self.waypoints:
            return "walk_waypoints"
        return "walk_to_target"


@dataclass
class LocalTaskMemory:
    """Ephemeral short-term tactical memory kept inside System One for one delegation."""

    steps_taken: int = 0
    subactions_completed: int = 0
    popups_dismissed: int = 0
    consecutive_stalls: int = 0
    obstacle_strikes: int = 0
    scroll_attempts: int = 0
    cumulative_dx_px: float = 0.0
    cumulative_dy_px: float = 0.0
    blocked_directions: dict[str, int] = field(default_factory=dict)
    recent_actions: list[str] = field(default_factory=list)
    last_event_note: str = ""
    start_frame_jpeg: bytes | None = None
    structural_changes: int = 0
    steps_since_structural_change: int = 0
    last_target_dist_px: float | None = None
    min_target_dist_px: float | None = None
    ever_saw_target_near: bool = False
    no_progress_walk_legs: int = 0
    offscreen_probes_used: int = 0
    total_traveled_px: float = 0.0

    def active_blocked_directions(self) -> list[str]:
        return [d for d, exp in self.blocked_directions.items() if exp > self.steps_taken]

    def mark_blocked_direction(self, direction: str, *, ttl_steps: int = 6) -> str:
        if direction in DIRECTION_TO_DEG:
            self.blocked_directions[direction] = self.steps_taken + ttl_steps
        return direction

    def mark_blocked_angle(self, angle_deg: float, *, ttl_steps: int = 6) -> str:
        best_dir = min(
            DIRECTION_TO_DEG.items(),
            key=lambda kv: abs(((kv[1] - angle_deg + 180.0) % 360.0) - 180.0),
        )[0]
        self.blocked_directions[best_dir] = self.steps_taken + ttl_steps
        return best_dir

    def record_action(self, summary: str) -> None:
        self.recent_actions.append(summary)
        if len(self.recent_actions) > 8:
            self.recent_actions = self.recent_actions[-8:]

    def to_policy_dict(self) -> dict[str, Any]:
        net_dist = math.hypot(self.cumulative_dx_px, self.cumulative_dy_px)
        return {
            "steps_taken": self.steps_taken,
            "subactions_completed": self.subactions_completed,
            "popups_dismissed": self.popups_dismissed,
            "obstacle_strikes": self.obstacle_strikes,
            "blocked_directions": self.active_blocked_directions(),
            "net_displacement_px": [round(self.cumulative_dx_px, 1), round(self.cumulative_dy_px, 1)],
            "net_displacement_dist_px": round(net_dist, 1),
            "recent_actions": self.recent_actions[-5:],
            "last_note": self.last_event_note,
        }


# --------------------------------------------------------------------------- #
# Narrow Visual Sensor Operators (S1-A)
# --------------------------------------------------------------------------- #
@dataclass
class BoxLocateReading:
    visible: bool
    visible_prob: float
    box_norm: tuple[float, float, float, float] | None
    center_norm: tuple[float, float] | None
    confidence: float
    risky_prob: float
    decide_ms: int
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class PopupCheckReading:
    blocking: bool
    blocking_prob: float
    close_center_norm: tuple[float, float] | None
    close_confidence: float
    decide_ms: int
    close_box_norm: tuple[float, float, float, float] | None = None
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConditionCheckReading:
    satisfied: bool
    prob: float
    decide_ms: int
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class OpenDirectionReading:
    direction: str | None
    confidence: float
    probabilities: dict[str, float]
    decide_ms: int
    raw: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class VisualSensor(Protocol):
    """
    Narrow S1-A visual perception protocol called on-demand by deterministic code skills.
    Does NOT own loop control flow or decide `done` / `escalate` on its own.
    """

    name: str

    async def locate_box(
        self, frame_bgr: np.ndarray, target_description: str, *, hint: str = "", objective: str = ""
    ) -> BoxLocateReading:
        ...

    async def check_popup(
        self, frame_bgr: np.ndarray, *, popup_examples_hint: str, popup_close_hint: str
    ) -> PopupCheckReading:
        ...

    async def check_condition(
        self,
        frame_bgr: np.ndarray,
        criteria_text: str,
        *,
        start_jpeg: bytes | None = None,
        tactical_state: dict[str, Any] | None = None,
    ) -> ConditionCheckReading:
        ...

    async def pick_open_direction(
        self,
        frame_bgr: np.ndarray,
        *,
        objective: str,
        avatar_norm: tuple[float, float],
        blocked_directions: list[str],
        hint: str = "",
    ) -> OpenDirectionReading:
        ...


def format_completion_criteria(
    completion_criteria: str,
    completion_checks: list[str] | None = None,
    completion_mode: str = "all",
) -> str:
    checks = [c.strip() for c in (completion_checks or []) if c and c.strip()]
    if not checks:
        return completion_criteria
    joiner = " AND " if completion_mode != "any" else " OR "
    joined = joiner.join(f"({c})" for c in checks)
    return (
        f"ALL of the following must hold: {joined}"
        if completion_mode != "any"
        else f"AT LEAST ONE of the following must hold: {joined}"
    )


def _direction_to_screen_point(
    direction: str,
    *,
    avatar_norm: tuple[float, float],
    step_norm: float,
) -> tuple[float, float]:
    angle_deg = DIRECTION_TO_DEG.get(direction, 0.0)
    rad = math.radians(angle_deg)
    tx = max(0.10, min(0.90, avatar_norm[0] + math.sin(rad) * step_norm))
    ty = max(0.12, min(0.88, avatar_norm[1] - math.cos(rad) * step_norm))
    return (round(tx, 3), round(ty, 3))


def _nearest_compass_direction(dx_norm: float, dy_norm: float) -> str:
    angle_deg = math.degrees(math.atan2(dx_norm, -dy_norm)) % 360.0
    return min(
        DIRECTION_TO_DEG.items(),
        key=lambda kv: abs(((kv[1] - angle_deg + 180.0) % 360.0) - 180.0),
    )[0]


class JevVisualSensor:
    """
    Focused S1-A Visual Sensor backed by TypeSafe Jev (`jev-1.14.0`).

    Replaces the monolithic 12-action `decide_tactical` brain with 4 crisp visual queries:
      1. `locate_box`: Noul(visible, risky) + Box(target)
      2. `check_popup`: Noul(popup_blocking) + Box(popup_close_button)
      3. `check_condition`: Noul(goal_completed) with optional before/after start_screen comparison
      4. `pick_open_direction`: Choice(8 compass arrows on compass overlay excluding blocked sectors)
    """

    name = "jev_visual_sensor"

    def __init__(
        self,
        jev_client: JevDecisionClient,
        *,
        resize_width: int = 480,
        jpeg_quality: int = 80,
    ) -> None:
        self.jev_client = jev_client
        self.resize_width = resize_width
        self.jpeg_quality = jpeg_quality

    async def locate_box(
        self,
        frame_bgr: np.ndarray,
        target_description: str,
        *,
        hint: str = "",
        objective: str = "",
    ) -> BoxLocateReading:
        jpg = encode_frame_jpeg(frame_bgr, resize_width=self.resize_width, jpeg_quality=self.jpeg_quality)
        out = await self.jev_client.locate_box(
            image_bytes=jpg,
            image_format="jpg",
            target_description=target_description,
            hint=hint,
            objective=objective,
        )
        box = out["target_box"]
        box_norm = (box.left, box.top, box.right, box.bottom) if box is not None else None
        return BoxLocateReading(
            visible=out["visible_prob"] >= 0.55,
            visible_prob=out["visible_prob"],
            box_norm=box_norm,
            center_norm=box.center if box is not None else None,
            confidence=box.confidence if box is not None else 0.0,
            risky_prob=out["risky_prob"],
            decide_ms=out["decide_ms"],
            raw=out,
        )

    async def check_popup(
        self,
        frame_bgr: np.ndarray,
        *,
        popup_examples_hint: str,
        popup_close_hint: str,
    ) -> PopupCheckReading:
        jpg = encode_frame_jpeg(frame_bgr, resize_width=self.resize_width, jpeg_quality=self.jpeg_quality)
        out = await self.jev_client.check_popup(
            image_bytes=jpg,
            image_format="jpg",
            popup_examples_hint=popup_examples_hint,
            popup_close_hint=popup_close_hint,
        )
        pbox = out["close_box"]
        close_box_norm = (pbox.left, pbox.top, pbox.right, pbox.bottom) if pbox is not None else None
        return PopupCheckReading(
            blocking=out["blocking_prob"] >= 0.68,
            blocking_prob=out["blocking_prob"],
            close_center_norm=pbox.center if pbox is not None else None,
            close_confidence=pbox.confidence if pbox is not None else 0.0,
            decide_ms=out["decide_ms"],
            close_box_norm=close_box_norm,
            raw=out,
        )

    async def check_condition(
        self,
        frame_bgr: np.ndarray,
        criteria_text: str,
        *,
        start_jpeg: bytes | None = None,
        tactical_state: dict[str, Any] | None = None,
    ) -> ConditionCheckReading:
        jpg = encode_frame_jpeg(frame_bgr, resize_width=self.resize_width, jpeg_quality=self.jpeg_quality)
        out = await self.jev_client.check_condition(
            image_bytes=jpg,
            image_format="jpg",
            criteria_text=criteria_text,
            start_image=(start_jpeg, "jpg") if start_jpeg is not None else None,
            tactical_state=tactical_state,
        )
        return ConditionCheckReading(
            satisfied=out["prob"] >= 0.75,
            prob=out["prob"],
            decide_ms=out["decide_ms"],
            raw=out,
        )

    async def pick_open_direction(
        self,
        frame_bgr: np.ndarray,
        *,
        objective: str,
        avatar_norm: tuple[float, float],
        blocked_directions: list[str],
        hint: str = "",
    ) -> OpenDirectionReading:
        compass_jpg = render_compass_overlay(
            frame_bgr,
            center_norm=avatar_norm,
            blocked_directions=blocked_directions,
            resize_width=self.resize_width,
            jpeg_quality=self.jpeg_quality,
        )
        out = await self.jev_client.pick_open_direction(
            compass_bytes=compass_jpg,
            image_format="jpg",
            objective=objective,
            blocked_directions=blocked_directions,
            hint=hint,
        )
        blocked_set = set(blocked_directions)
        chosen = out["direction"]
        if chosen not in DIRECTION_TO_DEG or chosen in blocked_set:
            cands = [
                (d, p)
                for d, p in (out["probabilities"] or {}).items()
                if d in DIRECTION_TO_DEG and d not in blocked_set
            ]
            if cands:
                cands.sort(key=lambda kv: kv[1], reverse=True)
                chosen = cands[0][0]
            else:
                chosen = next(
                    (
                        d
                        for d in ("move_S", "move_N", "move_E", "move_W", "move_SE", "move_SW", "move_NE", "move_NW")
                        if d not in blocked_set
                    ),
                    None,
                )
        return OpenDirectionReading(
            direction=chosen,
            confidence=out["confidence"],
            probabilities=out["probabilities"],
            decide_ms=out["decide_ms"],
            raw=out,
        )
