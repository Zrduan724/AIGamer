from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, runtime_checkable

import cv2
import numpy as np

from domains.game.controller.jev_client import DIRECTION_TO_DEG, JevDecisionClient
from domains.game.perception.motion import render_compass_overlay, render_coordinate_grid_overlay


TacticalActionKind = Literal[
    "walk_polyline",
    "tap",
    "dismiss_popup",
    "scroll_down",
    "scroll_up",
    "drag",
    "close_panel",
    "back",
    "wait",
    "done",
    "escalate",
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

    System One owns the entire closed loop (movement, obstacle recovery, routine popup dismissal,
    and multi-item repetition) until `completion_criteria` is satisfied or a genuine impasse occurs.
    """

    objective: str
    target_description: str
    completion_criteria: str
    # Goal-level multi-condition completion contract (takes precedence when non-empty)
    completion_checks: list[str] = field(default_factory=list)
    completion_mode: Literal["all", "any"] = "all"
    mode: Literal["auto", "spatial", "ui"] = "auto"
    hint: str = ""
    waypoints: list[tuple[float, float]] = field(default_factory=list)
    dwell_seconds: float = 0.0
    avatar_center_norm: tuple[float, float] = (0.50, 0.50)
    anchor_norm: tuple[float, float] = (0.50, 0.70)
    radius_norm: float = 0.14
    scroll_region_norm: tuple[float, float, float, float] = (0.12, 0.25, 0.55, 0.72)
    auto_dismiss_popups: bool = True
    # Safe exploration: allow close_panel / back recovery primitives on unfamiliar screens
    allow_exploration: bool = True
    allow_risky_targets: bool = False
    popup_examples_hint: str = "reward overlays, confirmation dialogs, notices, or story dialogues"
    popup_close_hint: str = (
        "the primary claim/confirm/close button (such as 'Confirm', 'Claim', 'OK', 'X', or tap-to-continue area)"
    )
    # Proactive persistence thresholds (favor finishing tasks locally before escalating to S2)
    done_prob_threshold: float = 0.80
    popup_prob_threshold: float = 0.72
    # Capability-test posture: escalate only on a near-certain strategic impasse
    escalate_conf_threshold: float = 0.95
    min_box_confidence: float = 0.28
    max_consecutive_stalls: int = 40
    max_popup_dismissals: int = 60
    # Structural screen-change detection (mean absolute pixel diff) and recovery-action budget
    structural_change_mad: float = 26.0
    max_recovery_actions: int = 40
    max_tap_no_effect: int = 12
    # Local per-action circuit breakers (keep global budgets generous, stop futile single-action loops fast)
    same_action_no_effect_limit: int = 2
    max_back_actions: int = 2
    app_package_name: str = ""
    explore_step_norm: float = 0.24
    resize_width: int = 480
    jpeg_quality: int = 80
    settle_delay_s: float = 0.55

    def allowed_actions(self) -> list[str]:
        if self.mode == "ui":
            acts = ["tap_target", "scroll_down", "scroll_up", "drag", "wait", "done", "escalate"]
        elif self.mode == "spatial":
            acts = ["walk_to_target", "explore_direction", "drag", "wait", "done", "escalate"]
        else:
            acts = [
                "walk_to_target",
                "tap_target",
                "explore_direction",
                "scroll_down",
                "scroll_up",
                "drag",
                "wait",
                "done",
                "escalate",
            ]
        if self.auto_dismiss_popups:
            acts.insert(0, "dismiss_popup")
        # Safe recovery primitives for unfamiliar screens (never spend money or rare currency)
        if self.allow_exploration:
            acts.extend(["close_panel", "back"])
        return acts


@dataclass
class LocalTaskMemory:
    """
    Ephemeral short-term tactical memory kept inside System One for the duration of one task.

    Prevents stateless wall-bumping and backtracking without polluting System Two's context.
    """

    steps_taken: int = 0
    subactions_completed: int = 0
    popups_dismissed: int = 0
    consecutive_stalls: int = 0
    consecutive_escalate_votes: int = 0
    cumulative_dx_px: float = 0.0
    cumulative_dy_px: float = 0.0
    last_step_moved: bool = True
    blocked_directions: dict[str, int] = field(default_factory=dict)  # dir_name -> expiry_step
    recent_actions: list[str] = field(default_factory=list)
    last_frame_hash: str = ""
    last_event_note: str = ""
    start_frame_jpeg: bytes | None = None
    # Structural screen-change tracking (kills long grinds after unexpected UI transitions)
    structural_changes: int = 0
    steps_since_structural_change: int = 0
    last_screen_mad: float = 0.0
    # Set when a structural change follows a panel/tap action (not our own walking), meaning the
    # delegated context may be gone (reward cutscene, forced dialog, new panel).
    unexpected_ui_transition: bool = False
    last_action_kind: str = ""
    recovery_actions: int = 0
    back_actions: int = 0
    # Per-action consecutive no-effect tracking + temporarily disabled futile actions
    action_no_effect_streak: dict[str, int] = field(default_factory=dict)
    disabled_actions: dict[str, int] = field(default_factory=dict)  # action_name -> expiry_step

    def active_blocked_directions(self) -> list[str]:
        return [d for d, exp in self.blocked_directions.items() if exp > self.steps_taken]

    def active_disabled_actions(self) -> list[str]:
        return [a for a, exp in self.disabled_actions.items() if exp > self.steps_taken]

    def disable_action(self, action_name: str, *, ttl_steps: int = 6) -> None:
        self.disabled_actions[action_name] = self.steps_taken + ttl_steps

    def record_action_outcome(self, action_name: str, *, had_effect: bool, limit: int = 2, ttl_steps: int = 6) -> bool:
        """
        Track consecutive no-effect attempts for `action_name`.
        Returns True if the streak reached `limit` and the action was disabled temporarily.
        """
        if had_effect:
            self.action_no_effect_streak[action_name] = 0
            return False
        streak = self.action_no_effect_streak.get(action_name, 0) + 1
        self.action_no_effect_streak[action_name] = streak
        if streak >= limit:
            self.disable_action(action_name, ttl_steps=ttl_steps)
            self.action_no_effect_streak[action_name] = 0
            return True
        return False

    def mark_blocked_direction(self, direction: str, *, ttl_steps: int = 4) -> str:
        """Explicitly block a compass sector (e.g. the exact explored direction that just hit a wall)."""
        if direction in DIRECTION_TO_DEG:
            self.blocked_directions[direction] = self.steps_taken + ttl_steps
        return direction

    def mark_blocked_angle(self, angle_deg: float, *, ttl_steps: int = 4) -> str:
        """Map a continuous blocked heading angle to its nearest compass sector and block it temporarily."""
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
            "consecutive_stalls": self.consecutive_stalls,
            "last_step_moved": self.last_step_moved,
            "blocked_directions": self.active_blocked_directions(),
            "disabled_actions": self.active_disabled_actions(),
            "net_displacement_px": [round(self.cumulative_dx_px, 1), round(self.cumulative_dy_px, 1)],
            "net_displacement_dist_px": round(net_dist, 1),
            "recent_actions": self.recent_actions[-5:],
            "last_note": self.last_event_note,
            "structural_changes": self.structural_changes,
            "steps_since_structural_change": self.steps_since_structural_change,
        }


@dataclass
class TacticalDecision:
    """Policy-agnostic action decision returned by any S1-A `TacticalPolicy` backend."""

    kind: TacticalActionKind
    waypoints: list[tuple[float, float]] = field(default_factory=list)
    tap_norm: tuple[float, float] | None = None
    confidence: float = 0.0
    goal_completed_prob: float = 0.0
    target_visible_prob: float = 0.0
    popup_blocking_prob: float = 0.0
    decide_ms: int = 0
    reason: str = ""
    raw_action: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class TacticalPolicy(Protocol):
    """
    Pluggable S1-A tactical brain interface (Option C).

    Current implementation: `JevTacticalPolicy` (sub-second Choice+Noul+Box fan-out).
    Future implementations (e.g., `FastVlmTacticalPolicy`) drop into `TacticalController`
    with zero changes to the controller, S1-B motor primitives, or System Two tool contract.
    """

    name: str

    async def decide(
        self,
        frame_bgr: np.ndarray,
        task: TacticalTaskSpec,
        memory: LocalTaskMemory,
    ) -> TacticalDecision:
        ...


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


class JevTacticalPolicy:
    """
    S1-A Tactical Policy backed by TypeSafe Jev (`jev-1.14.0`).

    Bridges fast visual grounding (Choice + Noul + Box) with continuous S1-B motor execution:
      - When a spatial target is visible (`target_box`), emits `walk_polyline([target_box.center])`
        so S1-B (`WaypointWalkController`) glides straight to it at 25 Hz optical-flow precision.
      - When a target is off-screen, selects the best non-blocked compass vector and converts it
        into an exploratory waypoint leg while filtering out recently blocked sectors.
      - Handles modal popups inline via `dismiss_popup` using `popup_close_box`.
      - Enforces proactive escalation gating so low-confidence `escalate` votes first attempt
        unblocked exploration or scrolling before waking System Two.
    """

    name = "jev_tactical_policy"

    def __init__(self, jev_client: JevDecisionClient) -> None:
        self.jev_client = jev_client

    def _pick_unblocked_direction(
        self,
        probs: dict[str, float],
        preferred: str,
        blocked: set[str],
    ) -> str | None:
        if preferred in DIRECTION_TO_DEG and preferred not in blocked:
            return preferred
        candidates = [
            (d, p)
            for d, p in probs.items()
            if d in DIRECTION_TO_DEG and d not in blocked
        ]
        if candidates:
            candidates.sort(key=lambda kv: kv[1], reverse=True)
            if candidates[0][1] >= 0.05:
                return candidates[0][0]
        # Proactive fallback: pick any non-blocked cardinal/diagonal direction
        for fallback in ("move_S", "move_N", "move_E", "move_W", "move_SE", "move_SW", "move_NE", "move_NW"):
            if fallback not in blocked:
                return fallback
        return None

    async def decide(
        self,
        frame_bgr: np.ndarray,
        task: TacticalTaskSpec,
        memory: LocalTaskMemory,
    ) -> TacticalDecision:
        disabled = set(memory.active_disabled_actions())
        allowed = [a for a in task.allowed_actions() if a not in disabled]
        if not allowed:
            allowed = ["wait", "escalate"]
        blocked_list = memory.active_blocked_directions()
        blocked_set = set(blocked_list)
        use_compass = "explore_direction" in allowed

        # Clean live frame for target_box / goal_completed / target_visible (add grid on step 1 if S2 hints use coords)
        chained_step = memory.subactions_completed >= 1 or memory.structural_changes >= 1
        has_coord_hint = (not chained_step) and (
            "(0." in task.hint
            or "(0." in task.target_description
            or "(0." in task.completion_criteria
        )
        if has_coord_hint:
            clean_jpg = render_coordinate_grid_overlay(
                frame_bgr,
                resize_width=task.resize_width,
                jpeg_quality=task.jpeg_quality,
                avatar_center_norm=task.avatar_center_norm,
            )
        else:
            clean_jpg = encode_frame_jpeg(
                frame_bgr,
                resize_width=task.resize_width,
                jpeg_quality=task.jpeg_quality,
            )

        # Separate compass-annotated frame centered on actual avatar_center_norm exclusively for explore_direction
        compass_image: tuple[bytes, str] | None = None
        if use_compass:
            compass_jpg = render_compass_overlay(
                frame_bgr,
                center_norm=task.avatar_center_norm,
                blocked_directions=blocked_list,
                resize_width=task.resize_width,
                jpeg_quality=task.jpeg_quality,
            )
            compass_image = (compass_jpg, "jpg")

        # Supply initial clean frame once the task has moved past step 1 so Jev can verify before/after deltas
        start_image: tuple[bytes, str] | None = (
            (memory.start_frame_jpeg, "jpg")
            if (memory.start_frame_jpeg is not None and memory.steps_taken > 1)
            else None
        )

        tactical_state_snapshot = memory.to_policy_dict()
        out = await self.jev_client.decide_tactical(
            image_bytes=clean_jpg,
            image_format="jpg",
            objective=task.objective,
            target_description=task.target_description,
            completion_criteria=task.completion_criteria,
            completion_checks=task.completion_checks or None,
            completion_mode=task.completion_mode,
            allow_risky_targets=task.allow_risky_targets,
            allowed_actions=allowed,
            tactical_state=tactical_state_snapshot,
            hint=task.hint,
            popup_examples_hint=task.popup_examples_hint,
            popup_close_hint=task.popup_close_hint,
            include_explore_direction=use_compass,
            start_image=start_image,
            compass_image=compass_image,
        )

        # Build a compact, serializable trace of exact Jev inputs & raw outputs for visual debugging
        jev_trace: dict[str, Any] = {
            "input": {
                "mode": task.mode,
                "objective": task.objective,
                "target_description": task.target_description,
                "completion_criteria": task.completion_criteria,
                "hint": task.hint,
                "allowed_actions": allowed,
                "avatar_center_norm": list(task.avatar_center_norm),
                "has_grid_overlay": has_coord_hint,
                "has_start_image": start_image is not None,
                "has_compass_image": compass_image is not None,
                "tactical_state": tactical_state_snapshot,
            },
            "output": {
                "action": out.action,
                "action_confidence": round(out.action_confidence, 3),
                "action_probabilities": {
                    k: round(float(v), 3) for k, v in (out.action_probabilities or {}).items()
                },
                "explore_direction": out.explore_direction,
                "explore_direction_confidence": round(out.explore_direction_confidence, 3),
                "explore_direction_probabilities": {
                    k: round(float(v), 3)
                    for k, v in (out.explore_direction_probabilities or {}).items()
                },
                "goal_completed_prob": round(out.goal_completed_prob, 3),
                "target_visible_prob": round(out.target_visible_prob, 3),
                "popup_blocking_prob": round(out.popup_blocking_prob, 3),
                "target_box": (
                    {
                        "left": round(out.target_box.left, 3),
                        "top": round(out.target_box.top, 3),
                        "right": round(out.target_box.right, 3),
                        "bottom": round(out.target_box.bottom, 3),
                        "center": [round(out.target_box.center[0], 3), round(out.target_box.center[1], 3)],
                        "confidence": round(out.target_box.confidence, 3),
                    }
                    if out.target_box is not None
                    else None
                ),
                "popup_close_box": (
                    {
                        "left": round(out.popup_close_box.left, 3),
                        "top": round(out.popup_close_box.top, 3),
                        "right": round(out.popup_close_box.right, 3),
                        "bottom": round(out.popup_close_box.bottom, 3),
                        "center": [
                            round(out.popup_close_box.center[0], 3),
                            round(out.popup_close_box.center[1], 3),
                        ],
                        "confidence": round(out.popup_close_box.confidence, 3),
                    }
                    if out.popup_close_box is not None
                    else None
                ),
                "decide_ms": out.decide_ms,
            },
        }

        def _attach_trace(dec: TacticalDecision) -> TacticalDecision:
            dec.metadata["jev_trace"] = jev_trace
            return dec

        tbox = out.target_box
        tbox_valid = tbox is not None and tbox.confidence >= task.min_box_confidence
        gbox = out.guide_highlight_box
        gbox_valid = gbox is not None and gbox.confidence >= max(0.35, task.min_box_confidence)

        # Tutorial/highlight fallback: if the originally requested tap target produced >= 2 no-effect taps
        # (tutorial soft-lock!) OR is missing while a bright tutorial pointing hand / golden ring is visible,
        # tap the tutorial highlight instead of hammering a locked banner.
        if (
            gbox_valid
            and gbox is not None
            and "tap_target" in allowed
            and out.action != "done"
            and (
                memory.action_no_effect_streak.get("tap", 0) >= 2
                or (
                    task.mode == "ui"
                    and not tbox_valid
                    and out.action in ("tap_target", "scroll_down", "close_panel")
                    and gbox.confidence >= 0.55
                )
            )
        ):
            return _attach_trace(
                TacticalDecision(
                    kind="tap",
                    tap_norm=gbox.center,
                    confidence=gbox.confidence,
                    goal_completed_prob=out.goal_completed_prob,
                    target_visible_prob=out.target_visible_prob,
                    popup_blocking_prob=out.popup_blocking_prob,
                    decide_ms=out.decide_ms,
                    raw_action="tap_target",
                    reason=f"jev_guide_highlight_tap({gbox.center[0]:.2f},{gbox.center[1]:.2f}, c={gbox.confidence:.2f})",
                    metadata={"box_conf": gbox.confidence, "source": "guide_highlight"},
                )
            )

        # 0a. Safety gate: block ONLY genuine real-money purchases / recharge / gacha (high threshold 0.72),
        #     and never block normal gameplay upgrades / builds / dispatches requested in objective.
        routine_gameplay = any(
            kw in task.objective or kw in task.target_description
            for kw in ("升级", "建造", "修建", "派遣", "领取", "upgrade", "build", "dispatch", "claim")
        )
        if (
            not task.allow_risky_targets
            and not routine_gameplay
            and out.target_is_risky_prob >= 0.72
            and out.action in ("tap_target", "walk_to_target")
        ):
            return _attach_trace(
                TacticalDecision(
                    kind="escalate",
                    confidence=out.target_is_risky_prob,
                    goal_completed_prob=out.goal_completed_prob,
                    target_visible_prob=out.target_visible_prob,
                    popup_blocking_prob=out.popup_blocking_prob,
                    decide_ms=out.decide_ms,
                    raw_action=out.action,
                    reason=f"risky_target_blocked(risk={out.target_is_risky_prob:.2f})",
                    metadata={"risky": True},
                )
            )

        # 0b. Unexpected UI transition after a panel/tap action: the original completion target is gone
        #     and at least one sub-action already succeeded -> treat as goal completion instead of
        #     grinding on a screen that no longer matches the delegated task context.
        #     Requires one step of observation after the change and a *non-confident* Jev action so a
        #     freshly opened panel (where Jev confidently continues, e.g. tapping 一键派遣) is not
        #     mistaken for task completion.
        if (
            memory.unexpected_ui_transition
            and memory.subactions_completed >= 1
            and memory.steps_since_structural_change >= 1
            and out.target_visible_prob < 0.35
            and out.popup_blocking_prob < task.popup_prob_threshold
            and out.action_confidence < 0.60
        ):
            return _attach_trace(
                TacticalDecision(
                    kind="done",
                    confidence=max(out.goal_completed_prob, 0.55),
                    goal_completed_prob=max(out.goal_completed_prob, 0.55),
                    target_visible_prob=out.target_visible_prob,
                    popup_blocking_prob=out.popup_blocking_prob,
                    decide_ms=out.decide_ms,
                    raw_action=out.action,
                    reason=(
                        f"ui_transition_completed(vis={out.target_visible_prob:.2f},"
                        f"subactions={memory.subactions_completed})"
                    ),
                    metadata={"ui_transition_done": True},
                )
            )

        # 0. In UI mode, if the explicitly requested target button/element IS clearly visible
        #    on the currently open panel/dialog (e.g. '获取', '前往', '领取' inside a star/notice panel),
        #    tap the requested target directly instead of letting `popup_blocking` dismiss the panel!
        if (
            task.mode == "ui"
            and "tap_target" in allowed
            and tbox_valid
            and tbox is not None
            and out.action != "done"
            and (
                (out.action == "tap_target" and out.target_visible_prob >= 0.45)
                or (out.target_visible_prob >= 0.65 and tbox.confidence >= 0.55)
            )
        ):
            return _attach_trace(
                TacticalDecision(
                    kind="tap",
                    tap_norm=tbox.center,
                    confidence=max(out.action_confidence, tbox.confidence),
                    goal_completed_prob=out.goal_completed_prob,
                    target_visible_prob=out.target_visible_prob,
                    popup_blocking_prob=out.popup_blocking_prob,
                    decide_ms=out.decide_ms,
                    raw_action="tap_target",
                    reason=f"jev_ui_target_priority_tap({tbox.center[0]:.2f},{tbox.center[1]:.2f}, c={tbox.confidence:.2f})",
                    metadata={"box_conf": tbox.confidence, "popup_prob": out.popup_blocking_prob},
                )
            )

        # 1. Completion check BEFORE modal popup interception when Jev explicitly confirms `done`
        #    (e.g. opening a target dialog/star panel raises `popup_blocking_prob` because the desired
        #    panel itself is now open on screen — that is goal completion, not an unexpected blocker).
        if (
            (out.popup_blocking_prob < 0.50 and out.goal_completed_prob >= task.done_prob_threshold)
            or (
                out.action == "done"
                and (
                    out.goal_completed_prob >= 0.60
                    or (
                        out.popup_blocking_prob < task.popup_prob_threshold
                        and (
                            out.goal_completed_prob >= 0.35
                            or out.action_confidence >= 0.25
                            or (memory.subactions_completed >= 1 and out.target_visible_prob < 0.35)
                        )
                    )
                    or (
                        task.mode == "ui"
                        and memory.subactions_completed >= 1
                        and out.action_confidence >= 0.50
                    )
                )
            )
        ):
            return _attach_trace(
                TacticalDecision(
                    kind="done",
                    confidence=max(out.goal_completed_prob, out.action_confidence),
                    goal_completed_prob=out.goal_completed_prob,
                    target_visible_prob=out.target_visible_prob,
                    popup_blocking_prob=out.popup_blocking_prob,
                    decide_ms=out.decide_ms,
                    raw_action=out.action,
                    reason=f"jev_done(done_prob={out.goal_completed_prob:.2f}, act={out.action})",
                )
            )

        # 2. Modal popup handling (for unexpected reward overlays / story dialogues blocking progress)
        if task.auto_dismiss_popups and (
            out.action == "dismiss_popup"
            or (out.popup_blocking_prob >= task.popup_prob_threshold and out.action != "done")
        ):
            pbox = out.popup_close_box
            tap_norm = (
                pbox.center
                if (pbox is not None and pbox.confidence >= task.min_box_confidence)
                else (0.50, 0.86)
            )
            return _attach_trace(
                TacticalDecision(
                    kind="dismiss_popup",
                    tap_norm=tap_norm,
                    confidence=max(out.action_confidence, out.popup_blocking_prob),
                    goal_completed_prob=out.goal_completed_prob,
                    target_visible_prob=out.target_visible_prob,
                    popup_blocking_prob=out.popup_blocking_prob,
                    decide_ms=out.decide_ms,
                    raw_action=out.action,
                    reason=f"jev_popup(prob={out.popup_blocking_prob:.2f})",
                    metadata={"box_conf": pbox.confidence if pbox else 0.0},
                )
            )

        # 3. Direct spatial walk to grounded target box (respecting blocked compass sectors!)
        if out.action == "walk_to_target" and "walk_to_target" in allowed:
            box_blocked = False
            if tbox_valid and tbox is not None:
                cx = max(0.06, min(0.94, tbox.center[0]))
                cy = max(0.08, min(0.92, tbox.center[1]))
                box_dir = _nearest_compass_direction(
                    cx - task.avatar_center_norm[0],
                    cy - task.avatar_center_norm[1],
                )
                if box_dir in blocked_set:
                    box_blocked = True
                else:
                    return _attach_trace(
                        TacticalDecision(
                            kind="walk_polyline",
                            waypoints=[(cx, cy)],
                            confidence=out.action_confidence,
                            goal_completed_prob=out.goal_completed_prob,
                            target_visible_prob=out.target_visible_prob,
                            popup_blocking_prob=out.popup_blocking_prob,
                            decide_ms=out.decide_ms,
                            raw_action=out.action,
                            reason=f"jev_walk_box({cx:.2f},{cy:.2f}, box_c={tbox.confidence:.2f})",
                            metadata={"box_conf": tbox.confidence, "source": "target_box", "direction": box_dir},
                        )
                    )
            # Target box unavailable OR lies behind a blocked wall -> proactively explore along open compass direction
            if use_compass:
                direction = self._pick_unblocked_direction(
                    out.explore_direction_probabilities, out.explore_direction, blocked_set
                )
                if direction is not None:
                    pt = _direction_to_screen_point(
                        direction,
                        avatar_norm=task.avatar_center_norm,
                        step_norm=task.explore_step_norm,
                    )
                    return _attach_trace(
                        TacticalDecision(
                            kind="walk_polyline",
                            waypoints=[pt],
                            confidence=out.explore_direction_confidence,
                            goal_completed_prob=out.goal_completed_prob,
                            target_visible_prob=out.target_visible_prob,
                            popup_blocking_prob=out.popup_blocking_prob,
                            decide_ms=out.decide_ms,
                            raw_action="explore_direction",
                            reason=(
                                f"jev_walk_reroute_blocked_box({direction}->{pt})"
                                if box_blocked
                                else f"jev_walk_fallback_explore({direction}->{pt})"
                            ),
                            metadata={"direction": direction, "source": "explore_fallback"},
                        )
                    )

        # 4. Direct UI tap on grounded target box
        if out.action == "tap_target" and "tap_target" in allowed:
            if tbox_valid and tbox is not None:
                return _attach_trace(
                    TacticalDecision(
                        kind="tap",
                        tap_norm=tbox.center,
                        confidence=out.action_confidence,
                        goal_completed_prob=out.goal_completed_prob,
                        target_visible_prob=out.target_visible_prob,
                        popup_blocking_prob=out.popup_blocking_prob,
                        decide_ms=out.decide_ms,
                        raw_action=out.action,
                        reason=f"jev_tap_box({tbox.center[0]:.2f},{tbox.center[1]:.2f}, c={tbox.confidence:.2f})",
                        metadata={"box_conf": tbox.confidence},
                    )
                )
            # In spatial/auto mode, if target_box isn't grounded for tapping, try guide highlight or escalate
            # instead of blindly scrolling a non-scrollable overworld map.
            if (
                "scroll_down" in allowed
                and task.mode == "ui"
                and out.target_visible_prob < 0.45
                and not memory.last_action_kind.startswith("scroll")
            ):
                return _attach_trace(
                    TacticalDecision(
                        kind="scroll_down",
                        confidence=0.45,
                        goal_completed_prob=out.goal_completed_prob,
                        target_visible_prob=out.target_visible_prob,
                        popup_blocking_prob=out.popup_blocking_prob,
                        decide_ms=out.decide_ms,
                        raw_action="scroll_down",
                        reason="jev_tap_missing_box->single_ui_scroll_probe",
                    )
                )
            if "drag" in allowed and out.target_visible_prob < 0.40:
                drag_dir = out.drag_direction if out.drag_direction in DIRECTION_TO_DEG else "move_E"
                return _attach_trace(
                    TacticalDecision(
                        kind="drag",
                        confidence=max(0.45, out.drag_direction_confidence),
                        goal_completed_prob=out.goal_completed_prob,
                        target_visible_prob=out.target_visible_prob,
                        popup_blocking_prob=out.popup_blocking_prob,
                        decide_ms=out.decide_ms,
                        raw_action="drag",
                        reason=f"jev_tap_missing_box->drag({drag_dir})",
                        metadata={"drag_direction": drag_dir, "drag_conf": out.drag_direction_confidence},
                    )
                )

        # 5. Spatial exploration along unblocked compass sector
        if out.action == "explore_direction" and use_compass:
            # If target is actually clearly boxed AND not behind a blocked sector, walk straight to box
            if tbox_valid and tbox is not None and out.target_visible_prob >= 0.70 and "walk_to_target" in allowed:
                cx = max(0.06, min(0.94, tbox.center[0]))
                cy = max(0.08, min(0.92, tbox.center[1]))
                box_dir = _nearest_compass_direction(
                    cx - task.avatar_center_norm[0],
                    cy - task.avatar_center_norm[1],
                )
                if box_dir not in blocked_set:
                    return _attach_trace(
                        TacticalDecision(
                            kind="walk_polyline",
                            waypoints=[(cx, cy)],
                            confidence=tbox.confidence,
                            goal_completed_prob=out.goal_completed_prob,
                            target_visible_prob=out.target_visible_prob,
                            popup_blocking_prob=out.popup_blocking_prob,
                            decide_ms=out.decide_ms,
                            raw_action="walk_to_target",
                            reason=f"jev_visible_box_override({cx:.2f},{cy:.2f})",
                            metadata={"box_conf": tbox.confidence, "source": "visible_box_override", "direction": box_dir},
                        )
                    )
            direction = self._pick_unblocked_direction(
                out.explore_direction_probabilities, out.explore_direction, blocked_set
            )
            if direction is not None:
                pt = _direction_to_screen_point(
                    direction,
                    avatar_norm=task.avatar_center_norm,
                    step_norm=task.explore_step_norm,
                )
                return _attach_trace(
                    TacticalDecision(
                        kind="walk_polyline",
                        waypoints=[pt],
                        confidence=out.explore_direction_confidence,
                        goal_completed_prob=out.goal_completed_prob,
                        target_visible_prob=out.target_visible_prob,
                        popup_blocking_prob=out.popup_blocking_prob,
                        decide_ms=out.decide_ms,
                        raw_action=out.action,
                        reason=f"jev_explore({direction}->{pt}, c={out.explore_direction_confidence:.2f})",
                        metadata={"direction": direction, "source": "explore"},
                    )
                )

        # 6. Explicit scroll / drag / wait / safe recovery (close_panel, back)
        if out.action in ("scroll_down", "scroll_up", "wait") and out.action in allowed:
            return _attach_trace(
                TacticalDecision(
                    kind=out.action,  # type: ignore[arg-type]
                    confidence=out.action_confidence,
                    goal_completed_prob=out.goal_completed_prob,
                    target_visible_prob=out.target_visible_prob,
                    popup_blocking_prob=out.popup_blocking_prob,
                    decide_ms=out.decide_ms,
                    raw_action=out.action,
                    reason=f"jev_{out.action}(c={out.action_confidence:.2f})",
                )
            )

        if out.action == "drag" and "drag" in allowed:
            drag_dir = out.drag_direction if out.drag_direction in DIRECTION_TO_DEG else "move_E"
            return _attach_trace(
                TacticalDecision(
                    kind="drag",
                    confidence=out.action_confidence,
                    goal_completed_prob=out.goal_completed_prob,
                    target_visible_prob=out.target_visible_prob,
                    popup_blocking_prob=out.popup_blocking_prob,
                    decide_ms=out.decide_ms,
                    raw_action="drag",
                    reason=f"jev_drag({drag_dir}, c={out.action_confidence:.2f})",
                    metadata={"drag_direction": drag_dir, "drag_conf": out.drag_direction_confidence},
                )
            )

        if out.action in ("close_panel", "back") and out.action in allowed:
            if out.action == "back" and (
                memory.back_actions >= task.max_back_actions
                or out.action_confidence < 0.60
            ):
                # Never press Android BACK with low confidence (prevents backing out to home/camera)
                return _attach_trace(
                    TacticalDecision(
                        kind="escalate",
                        confidence=max(0.70, out.action_confidence),
                        goal_completed_prob=out.goal_completed_prob,
                        target_visible_prob=out.target_visible_prob,
                        popup_blocking_prob=out.popup_blocking_prob,
                        decide_ms=out.decide_ms,
                        raw_action="back",
                        reason=f"back_guarded(used={memory.back_actions}, c={out.action_confidence:.2f})",
                    )
                )
            close_box = (
                out.popup_close_box
                if out.popup_close_box is not None
                and out.popup_close_box.confidence >= task.min_box_confidence
                else None
            )
            return _attach_trace(
                TacticalDecision(
                    kind=out.action,  # type: ignore[arg-type]
                    tap_norm=close_box.center if close_box is not None else None,
                    confidence=out.action_confidence,
                    goal_completed_prob=out.goal_completed_prob,
                    target_visible_prob=out.target_visible_prob,
                    popup_blocking_prob=out.popup_blocking_prob,
                    decide_ms=out.decide_ms,
                    raw_action=out.action,
                    reason=f"jev_{out.action}(c={out.action_confidence:.2f}, boxed={close_box is not None})",
                )
            )

        # 7. Proactive escalation gating: reject low-confidence escalate when an unblocked local recovery exists
        if out.action == "escalate" and out.action_confidence < task.escalate_conf_threshold:
            if tbox_valid and tbox is not None and "walk_to_target" in allowed and out.target_visible_prob >= 0.45:
                cx = max(0.06, min(0.94, tbox.center[0]))
                cy = max(0.08, min(0.92, tbox.center[1]))
                box_dir = _nearest_compass_direction(
                    cx - task.avatar_center_norm[0],
                    cy - task.avatar_center_norm[1],
                )
                if box_dir not in blocked_set:
                    return _attach_trace(
                        TacticalDecision(
                            kind="walk_polyline",
                            waypoints=[(cx, cy)],
                            confidence=tbox.confidence,
                            goal_completed_prob=out.goal_completed_prob,
                            target_visible_prob=out.target_visible_prob,
                            popup_blocking_prob=out.popup_blocking_prob,
                            decide_ms=out.decide_ms,
                            raw_action="walk_to_target",
                            reason=f"proactive_override_escalate->walk_box({cx:.2f},{cy:.2f})",
                            metadata={"direction": box_dir},
                        )
                    )
            if use_compass and memory.consecutive_stalls < task.max_consecutive_stalls - 1:
                direction = self._pick_unblocked_direction(
                    out.explore_direction_probabilities, out.explore_direction, blocked_set
                )
                if direction is not None:
                    pt = _direction_to_screen_point(
                        direction,
                        avatar_norm=task.avatar_center_norm,
                        step_norm=task.explore_step_norm,
                    )
                    return _attach_trace(
                        TacticalDecision(
                            kind="walk_polyline",
                            waypoints=[pt],
                            confidence=out.explore_direction_confidence,
                            goal_completed_prob=out.goal_completed_prob,
                            target_visible_prob=out.target_visible_prob,
                            popup_blocking_prob=out.popup_blocking_prob,
                            decide_ms=out.decide_ms,
                            raw_action="explore_direction",
                            reason=f"proactive_override_escalate(c={out.action_confidence:.2f})->explore({direction})",
                            metadata={"direction": direction},
                        )
                    )

        return _attach_trace(
            TacticalDecision(
                kind="escalate",
                confidence=out.action_confidence,
                goal_completed_prob=out.goal_completed_prob,
                target_visible_prob=out.target_visible_prob,
                popup_blocking_prob=out.popup_blocking_prob,
                decide_ms=out.decide_ms,
                raw_action=out.action,
                reason=f"policy_escalate(act={out.action}, c={out.action_confidence:.2f}, vis={out.target_visible_prob:.2f})",
            )
        )
