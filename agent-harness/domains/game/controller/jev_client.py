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
    Zero-fine-tuning System One visual perception client for TypeSafe Jev API.

    Uses focused parallel Choice + Noul + Box calls (`locate_box`, `check_popup`,
    `check_condition`, `pick_open_direction`, `check_state`).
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
