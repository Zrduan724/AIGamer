from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from domains.game.perception.motion import COMPASS_DIRECTIONS

DEFAULT_JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DEFAULT_JEV_MODEL = "jev-1.14.0"


def load_env_file(env_path: str | Path | None = None) -> dict[str, str]:
    """Load simple KEY=VALUE pairs from a .env file into os.environ (without overwriting existing vars)."""
    candidates: list[Path] = []
    if env_path is not None:
        candidates.append(Path(env_path))
    else:
        candidates.append(Path(__file__).resolve().parents[3] / ".env")
        candidates.append(Path.cwd() / ".env")

    loaded: dict[str, str] = {}
    for p in candidates:
        if not p.exists():
            continue
        for raw in p.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v
            if k:
                loaded[k] = v
        break
    return loaded


class JevBox(BaseModel):
    left: float
    top: float
    right: float
    bottom: float
    confidence: float = 0.0

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.left + self.right), 0.5 * (self.top + self.bottom))

    @property
    def width(self) -> float:
        return max(0.0, self.right - self.left)

    @property
    def height(self) -> float:
        return max(0.0, self.bottom - self.top)


class JevTacticalOutput(BaseModel):
    """Unified single-call Jev fan-out output for S1-A tactical control (UI + spatial walking + exploration)."""

    action: str  # walk_to_target | tap_target | dismiss_popup | explore_direction | scroll_down | scroll_up | drag | close_panel | back | wait | done | escalate
    action_confidence: float = 0.0
    action_probabilities: dict[str, float] = Field(default_factory=dict)
    explore_direction: str = "escalate"  # move_N..move_NW | escalate
    explore_direction_confidence: float = 0.0
    explore_direction_probabilities: dict[str, float] = Field(default_factory=dict)
    drag_direction: str = "move_E"  # 8 compass directions for camera pan / screen drag
    drag_direction_confidence: float = 0.0
    goal_completed_prob: float = 0.0
    target_visible_prob: float = 0.0
    popup_blocking_prob: float = 0.0
    target_is_risky_prob: float = 0.0
    target_box: JevBox | None = None
    popup_close_box: JevBox | None = None
    guide_highlight_box: JevBox | None = None
    decide_ms: int = 0
    model: str = ""
    usage: dict[str, Any] = Field(default_factory=dict)


DEFAULT_TACTICAL_ACTION_CRITERIA: dict[str, str] = {
    "walk_to_target": (
        "The desired floor item, NPC, doorway, or world object is visible on the map and the player "
        "character should walk to it using the virtual joystick."
    ),
    "tap_target": (
        "The desired UI button, icon, building bubble, menu entry, or interactive label is visible "
        "and should be tapped directly."
    ),
    "dismiss_popup": (
        "A modal popup, reward overlay, notice dialog, or story dialogue is covering the screen and "
        "should be claimed/dismissed so gameplay can continue."
    ),
    "explore_direction": (
        "The target is not currently visible on the map (or is behind a doorway/corridor), so the "
        "character should walk along an open unblocked compass arrow to explore and bring it into view."
    ),
    "scroll_down": "A scrollable UI list/panel is open and the target item is likely further down.",
    "scroll_up": "A scrollable UI list/panel is open and the target item is likely further up.",
    "drag": (
        "The map, camera, or horizontal carousel needs to be dragged/panned across the screen to bring an "
        "off-screen building, area, or page into view (without walking the character)."
    ),
    "close_panel": (
        "An unfamiliar panel, sub-screen, or dialog is open and none of the expected target elements are "
        "visible; close it via its X / close button to return to a known screen."
    ),
    "back": (
        "An unfamiliar nested screen or overlay is open and the safest recovery is the system back action "
        "(returns to the previous screen)."
    ),
    "wait": "The screen is mid-transition, loading, or playing an animation; wait briefly.",
    "done": "The task completion criteria are already fully satisfied on screen.",
    "escalate": (
        "The task faces a genuine strategic impasse (requires high-level choice, rare-currency decision, "
        "unexpected scene, or unresolvable blocker) that must be returned to System Two."
    ),
}


DEFAULT_DIRECTION_CRITERIA: dict[str, str] = {
    "move_N": "Arrow 1:N pointing straight up toward the top of the screen",
    "move_NE": "Arrow 2:NE pointing up-right",
    "move_E": "Arrow 3:E pointing right",
    "move_SE": "Arrow 4:SE pointing down-right",
    "move_S": "Arrow 5:S pointing down toward the bottom of the screen",
    "move_SW": "Arrow 6:SW pointing down-left",
    "move_W": "Arrow 7:W pointing left",
    "move_NW": "Arrow 8:NW pointing up-left",
    "escalate": "Every direction is completely blocked by walls/obstacles",
}


class JevDecisionClient:
    """
    Zero-fine-tuning System One visual perception & tactical decision client for TypeSafe Jev API.

    Uses Speculative Fan-out (1 HTTP call -> parallel Choice + Noul + Box answers).
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = DEFAULT_JEV_MODEL,
        endpoint: str = DEFAULT_JEV_ENDPOINT,
        timeout_s: float = 15.0,
        env_path: str | Path | None = None,
    ) -> None:
        if api_key is None:
            load_env_file(env_path)
            api_key = os.environ.get("TYPESAFE_API_KEY")
        if not api_key:
            raise ValueError(
                "TYPESAFE_API_KEY is not set. Pass api_key or configure agent-harness/.env."
            )
        self.api_key = api_key
        self.model = model
        self.endpoint = endpoint
        self.timeout_s = timeout_s

    def _post_json_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
                "TypeSafe-Danger-Zone-Images": "true",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Jev API HTTP {exc.code}: {err_body}") from exc

    @staticmethod
    def _parse_box(box_ans: Any) -> JevBox | None:
        if isinstance(box_ans, dict) and isinstance(box_ans.get("box"), dict):
            b = box_ans["box"]
            return JevBox(
                left=float(b["left"]),
                top=float(b["top"]),
                right=float(b["right"]),
                bottom=float(b["bottom"]),
                confidence=float(box_ans.get("confidence", 0.0)),
            )
        return None

    def decide_tactical_sync(
        self,
        *,
        image_bytes: bytes,
        image_format: str = "jpg",
        objective: str,
        target_description: str,
        completion_criteria: str,
        completion_checks: list[str] | None = None,
        completion_mode: str = "all",
        allow_risky_targets: bool = False,
        allowed_actions: list[str] | None = None,
        tactical_state: dict[str, Any] | None = None,
        hint: str = "",
        popup_examples_hint: str = "reward overlays, confirmation dialogs, notices, or story dialogues",
        popup_close_hint: str = (
            "the primary claim/confirm/close button (such as 'Confirm', 'Claim', 'OK', 'X', or tap-to-continue area)"
        ),
        include_explore_direction: bool = True,
        reference_image: tuple[bytes, str] | None = None,
        start_image: tuple[bytes, str] | None = None,
        compass_image: tuple[bytes, str] | None = None,
    ) -> JevTacticalOutput:
        """
        Execute one parallel Jev System One fan-out call for unified tactical control:
          - Choice: `action` (walk_to_target / tap_target / dismiss_popup / explore_direction / scroll / wait / close_panel / back / done / escalate)
          - Choice (optional): `explore_direction` (8 compass directions for off-screen navigation/corridor search)
          - Noul:   `goal_completed`, `target_visible`, `popup_blocking`, `target_is_risky`
          - Box:    `target_box`, `popup_close_box`

        Completion contract: `completion_checks` (multi-condition goal-level criteria) takes
        precedence over the legacy single `completion_criteria` string. `completion_mode="all"`
        requires every check; `"any"` requires at least one.

        Visual assets are cleanly separated:
          - `screen` (`frame-current`): clean live frame (optionally with subtle coordinate grid) for box localization & completion check.
          - `start_screen` (`frame-start`, optional): clean initial frame at task start for before/after delta verification (pickups, coin counter increase, position shift).
          - `compass_screen` (`frame-compass`, optional): compass-annotated frame centered on avatar used exclusively for `explore_direction`.
        """
        # Goal-level multi-condition completion contract
        checks = [c.strip() for c in (completion_checks or []) if c and c.strip()]
        if checks:
            joiner = " AND " if completion_mode != "any" else " OR "
            criteria_text = joiner.join(f"({c})" for c in checks)
            criteria_label = (
                f"ALL of the following must hold: {criteria_text}"
                if completion_mode != "any"
                else f"AT LEAST ONE of the following must hold: {criteria_text}"
            )
        else:
            criteria_text = completion_criteria
            criteria_label = completion_criteria

        t0 = time.monotonic()
        screen_key = "frame-current"
        assets: dict[str, Any] = {
            screen_key: {
                "type": "image",
                "format": image_format.lower(),
                "data_base64": base64.b64encode(image_bytes).decode("ascii"),
            }
        }
        state: dict[str, Any] = {
            "screen": screen_key,
            "objective": objective,
            "completion_criteria": criteria_label,
        }
        if start_image is not None:
            start_bytes, start_fmt = start_image
            start_key = "frame-start"
            assets[start_key] = {
                "type": "image",
                "format": start_fmt.lower(),
                "data_base64": base64.b64encode(start_bytes).decode("ascii"),
            }
            state["start_screen"] = start_key
        if compass_image is not None:
            compass_bytes, compass_fmt = compass_image
            compass_key = "frame-compass"
            assets[compass_key] = {
                "type": "image",
                "format": compass_fmt.lower(),
                "data_base64": base64.b64encode(compass_bytes).decode("ascii"),
            }
            state["compass_screen"] = compass_key
        if tactical_state:
            state["tactical_memory"] = tactical_state
        if reference_image is not None:
            ref_bytes, ref_fmt = reference_image
            ref_key = "target-reference"
            assets[ref_key] = {
                "type": "image",
                "format": ref_fmt.lower(),
                "data_base64": base64.b64encode(ref_bytes).decode("ascii"),
            }
            state["target_reference_image"] = ref_key

        criteria = (
            {
                k: DEFAULT_TACTICAL_ACTION_CRITERIA[k]
                for k in allowed_actions
                if k in DEFAULT_TACTICAL_ACTION_CRITERIA
            }
            if allowed_actions
            else dict(DEFAULT_TACTICAL_ACTION_CRITERIA)
        )

        # Fade/drop opening-step coordinate hints once a sub-action succeeded or the screen
        # structurally shifted, so stale step-1 coordinates never pull step 2+ back to old pixels.
        subactions_done = int((tactical_state or {}).get("subactions_completed") or 0)
        struct_changes = int((tactical_state or {}).get("structural_changes") or 0)
        chained_next_step = subactions_done >= 1 or struct_changes >= 1
        effective_hint = "" if (chained_next_step and "(0." in hint) else hint
        if effective_hint:
            state["hint"] = effective_hint

        hint_clause = f" Tactical hint: {effective_hint}." if effective_hint else ""
        compare_clause = (
            " Compare `start_screen` (when this subtask began) against `screen` (now) — check "
            "whether target items disappeared, top HUD counters increased, or the character reached the goal."
            if start_image is not None
            else ""
        )
        memory_clause = (
            " Also consider `tactical_memory` (completed sub-actions, net displacement, recent actions, blocked directions, disabled_actions, and last_note)."
            if tactical_state
            else ""
        )
        compass_ref = "`compass_screen`" if compass_image is not None else "`screen`"

        if chained_next_step:
            box_target_instr = (
                f"the SINGLE next UI button, green checkmark/confirm button, highlighted element, or map object "
                f"currently visible in `screen` needed RIGHT NOW to advance `{objective}` "
                f"(initial reference was `{target_description}`, which may already have transitioned).{hint_clause}"
            )
            visible_instr = (
                f"Is the next actionable target needed to advance `{objective}` (or `{target_description}`) "
                f"clearly visible in `screen`?{hint_clause}"
            )
        else:
            box_target_instr = (
                f"{target_description} in `screen` (or if obscured/locked, any glowing tutorial-highlighted "
                f"button advancing `{objective}`).{hint_clause}"
            )
            visible_instr = f"Is {target_description} clearly visible in `screen`?{hint_clause}"

        questions: dict[str, Any] = {
            "action": {
                "type": "choice",
                "instructions": (
                    f"Look at the mobile game screenshot in `screen`. Tactical objective: {objective}. "
                    f"Completion criteria: {criteria_label}.{hint_clause}{compare_clause}{memory_clause} "
                    f"Choose the single best next action to finish the task autonomously."
                ),
                "criteria": criteria,
            },
            "goal_completed": {
                "type": "noul",
                "instructions": (
                    f"Is the completion condition already fully satisfied in `screen`: {criteria_label}?"
                    f"{compare_clause}{memory_clause}"
                ),
            },
            "target_visible": {
                "type": "noul",
                "instructions": visible_instr,
            },
            "popup_blocking": {
                "type": "noul",
                "instructions": (
                    f"Is a modal popup, reward overlay, notice, or blocking story dialogue ({popup_examples_hint}) "
                    "currently covering `screen`?"
                ),
            },
            "target_is_risky": {
                "type": "noul",
                "instructions": (
                    f"Does the next action toward `{objective}` in `screen` lead to real-money purchase, recharge, "
                    "gacha/card-pull, premium-currency spending, or an irreversible resource-consuming action? "
                    "Answer yes only if tapping it would spend money or rare currency."
                ),
            },
            "target_box": {
                "type": "box",
                "instructions": box_target_instr,
            },
            "popup_close_box": {
                "type": "box",
                "instructions": f"{popup_close_hint} on any active popup in `screen`",
            },
            "guide_highlight_box": {
                "type": "box",
                "instructions": (
                    "any bright tutorial pointing hand finger, glowing yellow/golden ring, or highlighted green "
                    "checkmark button currently emphasized for the player to tap in `screen`"
                ),
            },
        }

        if include_explore_direction and "explore_direction" in criteria:
            questions["explore_direction"] = {
                "type": "choice",
                "instructions": (
                    f"Looking at the 8-direction compass arrows centered on the player character in {compass_ref}, "
                    f"choose an open, unblocked arrow that explores toward: {objective}.{hint_clause}{memory_clause} "
                    f"Avoid walls, furniture, counters, and any red (X) blocked directions."
                ),
                "criteria": DEFAULT_DIRECTION_CRITERIA,
            }

        if "drag" in criteria:
            questions["drag_direction"] = {
                "type": "choice",
                "instructions": (
                    f"If you need to pan/drag the camera or slide a page in `screen` to reveal {target_description}, "
                    "which direction should the VIEWPORT move toward? (e.g. move_E pans the camera right to see "
                    "areas to the east; move_S pans down)."
                ),
                "criteria": {k: v for k, v in DEFAULT_DIRECTION_CRITERIA.items() if k != "escalate"},
            }

        payload = {
            "model": self.model,
            "state": state,
            "assets": assets,
            "questions": questions,
        }
        raw = self._post_json_sync(payload)
        decide_ms = max(1, int((time.monotonic() - t0) * 1000))
        answers = raw.get("answers", {})

        act_ans = answers.get("action", {})
        dir_ans = answers.get("explore_direction", {})
        drag_ans = answers.get("drag_direction", {})
        done_ans = answers.get("goal_completed", {})
        vis_ans = answers.get("target_visible", {})
        pop_ans = answers.get("popup_blocking", {})
        risk_ans = answers.get("target_is_risky", {})

        return JevTacticalOutput(
            action=str(act_ans.get("choice", "escalate")),
            action_confidence=float(act_ans.get("confidence", 0.0)),
            action_probabilities={
                str(k): float(v) for k, v in (act_ans.get("probabilities") or {}).items()
            },
            explore_direction=str(dir_ans.get("choice", "escalate")),
            explore_direction_confidence=float(dir_ans.get("confidence", 0.0)),
            explore_direction_probabilities={
                str(k): float(v) for k, v in (dir_ans.get("probabilities") or {}).items()
            },
            drag_direction=str(drag_ans.get("choice", "move_E")),
            drag_direction_confidence=float(drag_ans.get("confidence", 0.0)),
            goal_completed_prob=float(done_ans.get("noul", 0.0)),
            target_visible_prob=float(vis_ans.get("noul", 0.0)),
            popup_blocking_prob=float(pop_ans.get("noul", 0.0)),
            target_is_risky_prob=0.0 if allow_risky_targets else float(risk_ans.get("noul", 0.0)),
            target_box=self._parse_box(answers.get("target_box")),
            popup_close_box=self._parse_box(answers.get("popup_close_box")),
            guide_highlight_box=self._parse_box(answers.get("guide_highlight_box")),
            decide_ms=decide_ms,
            model=str(raw.get("model", self.model)),
            usage=dict(raw.get("usage") or {}),
        )

    async def decide_tactical(
        self,
        *,
        image_bytes: bytes,
        image_format: str = "jpg",
        objective: str,
        target_description: str,
        completion_criteria: str,
        completion_checks: list[str] | None = None,
        completion_mode: str = "all",
        allow_risky_targets: bool = False,
        allowed_actions: list[str] | None = None,
        tactical_state: dict[str, Any] | None = None,
        hint: str = "",
        popup_examples_hint: str = "reward overlays, confirmation dialogs, notices, or story dialogues",
        popup_close_hint: str = (
            "the primary claim/confirm/close button (such as 'Confirm', 'Claim', 'OK', 'X', or tap-to-continue area)"
        ),
        include_explore_direction: bool = True,
        reference_image: tuple[bytes, str] | None = None,
        start_image: tuple[bytes, str] | None = None,
        compass_image: tuple[bytes, str] | None = None,
    ) -> JevTacticalOutput:
        return await asyncio.to_thread(
            self.decide_tactical_sync,
            image_bytes=image_bytes,
            image_format=image_format,
            objective=objective,
            target_description=target_description,
            completion_criteria=completion_criteria,
            completion_checks=completion_checks,
            completion_mode=completion_mode,
            allow_risky_targets=allow_risky_targets,
            allowed_actions=allowed_actions,
            tactical_state=tactical_state,
            hint=hint,
            popup_examples_hint=popup_examples_hint,
            popup_close_hint=popup_close_hint,
            include_explore_direction=include_explore_direction,
            reference_image=reference_image,
            start_image=start_image,
            compass_image=compass_image,
        )

    def check_state_sync(
        self,
        *,
        image_bytes: bytes,
        questions: dict[str, str],
        image_format: str = "jpg",
    ) -> tuple[dict[str, float], int]:
        """Lightweight multi-Noul screen state probe (1 parallel call for scene/state verification)."""
        t0 = time.monotonic()
        screen_key = "frame-probe"
        payload = {
            "model": self.model,
            "state": {"screen": screen_key},
            "assets": {
                screen_key: {
                    "type": "image",
                    "format": image_format.lower(),
                    "data_base64": base64.b64encode(image_bytes).decode("ascii"),
                }
            },
            "questions": {
                k: {"type": "noul", "instructions": instr} for k, instr in questions.items()
            },
        }
        raw = self._post_json_sync(payload)
        ms = max(1, int((time.monotonic() - t0) * 1000))
        probs = {
            k: float((raw.get("answers", {}).get(k) or {}).get("noul", 0.0))
            for k in questions
        }
        return probs, ms

    async def check_state(
        self,
        *,
        image_bytes: bytes,
        questions: dict[str, str],
        image_format: str = "jpg",
    ) -> tuple[dict[str, float], int]:
        return await asyncio.to_thread(
            self.check_state_sync,
            image_bytes=image_bytes,
            questions=questions,
            image_format=image_format,
        )

    # ------------------------------------------------------------------ #
    # Narrow Visual Sensor Operators (called on-demand by code skills)
    # ------------------------------------------------------------------ #
    def locate_box_sync(
        self,
        *,
        image_bytes: bytes,
        target_description: str,
        hint: str = "",
        objective: str = "",
        image_format: str = "jpg",
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        screen_key = "frame-locate"
        hint_clause = f" Hint: {hint}." if hint else ""
        obj_clause = f" Goal context: {objective}." if objective else ""
        payload = {
            "model": self.model,
            "state": {"screen": screen_key, "target": target_description},
            "assets": {
                screen_key: {
                    "type": "image",
                    "format": image_format.lower(),
                    "data_base64": base64.b64encode(image_bytes).decode("ascii"),
                }
            },
            "questions": {
                "target_visible": {
                    "type": "noul",
                    "instructions": f"Is {target_description} clearly visible in `screen`?{hint_clause}",
                },
                "target_is_risky": {
                    "type": "noul",
                    "instructions": (
                        f"Does {target_description} in `screen` trigger a real-money purchase, recharge, "
                        "or paid gacha pull? Answer yes only if tapping it spends real money or rare gems."
                    ),
                },
                "target_box": {
                    "type": "box",
                    "instructions": f"{target_description} in `screen`.{hint_clause}{obj_clause}",
                },
            },
        }
        raw = self._post_json_sync(payload)
        ms = max(1, int((time.monotonic() - t0) * 1000))
        ans = raw.get("answers", {})
        return {
            "visible_prob": float((ans.get("target_visible") or {}).get("noul", 0.0)),
            "risky_prob": float((ans.get("target_is_risky") or {}).get("noul", 0.0)),
            "target_box": self._parse_box(ans.get("target_box")),
            "decide_ms": ms,
        }

    async def locate_box(
        self,
        *,
        image_bytes: bytes,
        target_description: str,
        hint: str = "",
        objective: str = "",
        image_format: str = "jpg",
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.locate_box_sync,
            image_bytes=image_bytes,
            target_description=target_description,
            hint=hint,
            objective=objective,
            image_format=image_format,
        )

    def check_popup_sync(
        self,
        *,
        image_bytes: bytes,
        popup_examples_hint: str,
        popup_close_hint: str,
        image_format: str = "jpg",
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        screen_key = "frame-popup"
        payload = {
            "model": self.model,
            "state": {"screen": screen_key},
            "assets": {
                screen_key: {
                    "type": "image",
                    "format": image_format.lower(),
                    "data_base64": base64.b64encode(image_bytes).decode("ascii"),
                }
            },
            "questions": {
                "popup_blocking": {
                    "type": "noul",
                    "instructions": (
                        f"Is a modal popup, reward overlay, notice, or blocking story dialogue "
                        f"({popup_examples_hint}) currently covering `screen`?"
                    ),
                },
                "popup_close_box": {
                    "type": "box",
                    "instructions": f"{popup_close_hint} on any active popup or dialogue in `screen`",
                },
            },
        }
        raw = self._post_json_sync(payload)
        ms = max(1, int((time.monotonic() - t0) * 1000))
        ans = raw.get("answers", {})
        return {
            "blocking_prob": float((ans.get("popup_blocking") or {}).get("noul", 0.0)),
            "close_box": self._parse_box(ans.get("popup_close_box")),
            "decide_ms": ms,
        }

    async def check_popup(
        self,
        *,
        image_bytes: bytes,
        popup_examples_hint: str,
        popup_close_hint: str,
        image_format: str = "jpg",
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.check_popup_sync,
            image_bytes=image_bytes,
            popup_examples_hint=popup_examples_hint,
            popup_close_hint=popup_close_hint,
            image_format=image_format,
        )

    def check_condition_sync(
        self,
        *,
        image_bytes: bytes,
        criteria_text: str,
        start_image: tuple[bytes, str] | None = None,
        tactical_state: dict[str, Any] | None = None,
        image_format: str = "jpg",
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        screen_key = "frame-now"
        assets: dict[str, Any] = {
            screen_key: {
                "type": "image",
                "format": image_format.lower(),
                "data_base64": base64.b64encode(image_bytes).decode("ascii"),
            }
        }
        state: dict[str, Any] = {"screen": screen_key}
        compare_clause = ""
        if start_image is not None:
            sb, sf = start_image
            assets["frame-start"] = {
                "type": "image",
                "format": sf.lower(),
                "data_base64": base64.b64encode(sb).decode("ascii"),
            }
            state["start_screen"] = "frame-start"
            compare_clause = " Compare `start_screen` against `screen` (items vanished, counters rose, or modal closed)."
        if tactical_state:
            state["progress"] = tactical_state
        payload = {
            "model": self.model,
            "state": state,
            "assets": assets,
            "questions": {
                "goal_completed": {
                    "type": "noul",
                    "instructions": f"Is this condition satisfied in `screen`: {criteria_text}?{compare_clause}",
                }
            },
        }
        raw = self._post_json_sync(payload)
        ms = max(1, int((time.monotonic() - t0) * 1000))
        prob = float((raw.get("answers", {}).get("goal_completed") or {}).get("noul", 0.0))
        return {"prob": prob, "decide_ms": ms}

    async def check_condition(
        self,
        *,
        image_bytes: bytes,
        criteria_text: str,
        start_image: tuple[bytes, str] | None = None,
        tactical_state: dict[str, Any] | None = None,
        image_format: str = "jpg",
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.check_condition_sync,
            image_bytes=image_bytes,
            criteria_text=criteria_text,
            start_image=start_image,
            tactical_state=tactical_state,
            image_format=image_format,
        )

    def pick_open_direction_sync(
        self,
        *,
        compass_bytes: bytes,
        objective: str,
        blocked_directions: list[str] | None = None,
        hint: str = "",
        image_format: str = "jpg",
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        key = "frame-compass"
        hint_clause = f" Hint: {hint}." if hint else ""
        payload = {
            "model": self.model,
            "state": {
                "compass_screen": key,
                "blocked_directions": list(blocked_directions or []),
            },
            "assets": {
                key: {
                    "type": "image",
                    "format": image_format.lower(),
                    "data_base64": base64.b64encode(compass_bytes).decode("ascii"),
                }
            },
            "questions": {
                "direction": {
                    "type": "choice",
                    "instructions": (
                        f"Looking at the 8-direction compass arrows centered on the player in `compass_screen`, "
                        f"choose an open, unblocked arrow that moves around obstacles toward: {objective}.{hint_clause} "
                        "Never pick red (X) blocked directions."
                    ),
                    "criteria": DEFAULT_DIRECTION_CRITERIA,
                }
            },
        }
        raw = self._post_json_sync(payload)
        ms = max(1, int((time.monotonic() - t0) * 1000))
        ans = raw.get("answers", {}).get("direction", {})
        return {
            "direction": str(ans.get("choice", "escalate")),
            "confidence": float(ans.get("confidence", 0.0)),
            "probabilities": {str(k): float(v) for k, v in (ans.get("probabilities") or {}).items()},
            "decide_ms": ms,
        }

    async def pick_open_direction(
        self,
        *,
        compass_bytes: bytes,
        objective: str,
        blocked_directions: list[str] | None = None,
        hint: str = "",
        image_format: str = "jpg",
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self.pick_open_direction_sync,
            compass_bytes=compass_bytes,
            objective=objective,
            blocked_directions=blocked_directions,
            hint=hint,
            image_format=image_format,
        )


DIRECTION_TO_DEG: dict[str, float] = dict(COMPASS_DIRECTIONS)
