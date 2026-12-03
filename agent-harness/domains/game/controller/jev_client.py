from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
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


class JevNavDecision(BaseModel):
    """Structured output returned by one parallel Jev System One fan-out call."""

    direction: str
    direction_confidence: float = 0.0
    direction_probabilities: dict[str, float] = Field(default_factory=dict)
    target_visible_prob: float = 0.0
    reached_target_prob: float = 0.0
    popup_blocking_prob: float = 0.0
    target_box: JevBox | None = None
    decide_ms: int = 0
    model: str = ""
    usage: dict[str, Any] = Field(default_factory=dict)


DEFAULT_DIRECTION_CRITERIA: dict[str, str] = {
    "move_N": "Arrow 1:N pointing straight up toward the top of the screen",
    "move_NE": "Arrow 2:NE pointing up-right",
    "move_E": "Arrow 3:E pointing right",
    "move_SE": "Arrow 4:SE pointing down-right",
    "move_S": "Arrow 5:S pointing down toward the bottom of the screen",
    "move_SW": "Arrow 6:SW pointing down-left",
    "move_W": "Arrow 7:W pointing left",
    "move_NW": "Arrow 8:NW pointing up-left",
    "escalate": "Path is completely blocked, no valid direction exists, or a popup blocks gameplay",
}


class JevDecisionClient:
    """
    Zero-fine-tuning System One visual decision client for TypeSafe Jev API.

    Uses Speculative Fan-out (1 HTTP call -> parallel Choice + Noul + Box answers):
      - Choice: `direction` (8 compass directions + escalate, with calibrated probabilities)
      - Noul:   `target_visible`, `reached_target`, `popup_blocking`
      - Box:    `target_box` (normalized [left, top, right, bottom] for precise steering / arrival)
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

    def decide_navigation_sync(
        self,
        *,
        image_bytes: bytes,
        image_format: str = "jpg",
        goal: str,
        target_description: str,
        motion_feedback: dict[str, Any] | None = None,
        offscreen_hint: str = "",
        include_box: bool = True,
        reference_image: tuple[bytes, str] | None = None,
    ) -> JevNavDecision:
        """
        Execute a single parallel Jev System One call for joystick navigation.
        """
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
            "goal": goal,
        }
        if motion_feedback:
            state["motion_feedback"] = motion_feedback
        if offscreen_hint:
            state["offscreen_hint"] = offscreen_hint
        if reference_image is not None:
            ref_bytes, ref_fmt = reference_image
            ref_key = "target-reference"
            assets[ref_key] = {
                "type": "image",
                "format": ref_fmt.lower(),
                "data_base64": base64.b64encode(ref_bytes).decode("ascii"),
            }
            state["target_reference_image"] = ref_key

        dir_instructions = (
            f"Looking at the 8-direction compass arrows centered on the player character in `screen`, "
            f"choose the arrow that moves the player toward: {goal}. "
            f"Avoid walls, furniture, tables, and any red (X) blocked directions. "
            f"If the target is not currently visible in `screen`, follow `offscreen_hint` toward open corridors or doorways."
        )

        questions: dict[str, Any] = {
            "direction": {
                "type": "choice",
                "instructions": dir_instructions,
                "criteria": DEFAULT_DIRECTION_CRITERIA,
            },
            "target_visible": {
                "type": "noul",
                "instructions": f"Is {target_description} clearly visible in `screen`?",
            },
            "reached_target": {
                "type": "noul",
                "instructions": (
                    f"Is the player character at the center of the compass already standing right next to "
                    f"or touching {target_description} in `screen`?"
                ),
            },
            "popup_blocking": {
                "type": "noul",
                "instructions": (
                    "Is a full-screen modal popup, reward screen ('恭喜获得'), or dialog box currently "
                    "blocking normal character movement in `screen`?"
                ),
            },
        }
        if include_box:
            questions["target_box"] = {
                "type": "box",
                "instructions": f"{target_description} in `screen`",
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

        dir_ans = answers.get("direction", {})
        vis_ans = answers.get("target_visible", {})
        reach_ans = answers.get("reached_target", {})
        pop_ans = answers.get("popup_blocking", {})
        box_ans = answers.get("target_box", {})

        parsed_box: JevBox | None = None
        if isinstance(box_ans, dict) and isinstance(box_ans.get("box"), dict):
            b = box_ans["box"]
            parsed_box = JevBox(
                left=float(b["left"]),
                top=float(b["top"]),
                right=float(b["right"]),
                bottom=float(b["bottom"]),
                confidence=float(box_ans.get("confidence", 0.0)),
            )

        return JevNavDecision(
            direction=str(dir_ans.get("choice", "escalate")),
            direction_confidence=float(dir_ans.get("confidence", 0.0)),
            direction_probabilities={
                str(k): float(v) for k, v in (dir_ans.get("probabilities") or {}).items()
            },
            target_visible_prob=float(vis_ans.get("noul", 0.0)),
            reached_target_prob=float(reach_ans.get("noul", 0.0)),
            popup_blocking_prob=float(pop_ans.get("noul", 0.0)),
            target_box=parsed_box,
            decide_ms=decide_ms,
            model=str(raw.get("model", self.model)),
            usage=dict(raw.get("usage") or {}),
        )

    async def decide_navigation(
        self,
        *,
        image_bytes: bytes,
        image_format: str = "jpg",
        goal: str,
        target_description: str,
        motion_feedback: dict[str, Any] | None = None,
        offscreen_hint: str = "",
        include_box: bool = True,
        reference_image: tuple[bytes, str] | None = None,
    ) -> JevNavDecision:
        return await asyncio.to_thread(
            self.decide_navigation_sync,
            image_bytes=image_bytes,
            image_format=image_format,
            goal=goal,
            target_description=target_description,
            motion_feedback=motion_feedback,
            offscreen_hint=offscreen_hint,
            include_box=include_box,
            reference_image=reference_image,
        )


DIRECTION_TO_DEG: dict[str, float] = dict(COMPASS_DIRECTIONS)
