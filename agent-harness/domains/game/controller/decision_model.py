from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field

from domains.game.controller.specification import ControllerSpecification
from domains.game.perception.observation import CandidateTarget, Observation
from models.base import Message, ModelAdapter


class SystemOneDecision(BaseModel):
    """Structured output of System One fast decision model."""

    action: str
    target_id: str | None = None
    reason: str = ""
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    decide_ms: int = 0


class DecisionModel(ABC):
    """Fast System One decision policy: pi(a_t | o_t, g, h_t, C)."""

    name: str = "system_one"

    @abstractmethod
    async def decide(
        self,
        *,
        observation: Observation,
        spec: ControllerSpecification,
        history: list[dict[str, Any]],
    ) -> SystemOneDecision:
        ...


class HeuristicFastDecisionModel(DecisionModel):
    """
    Low-latency deterministic/heuristic System One decision model (~20-60ms)
    for local offline frame regression and zero-API-key Navigate POC benchmarks.
    Selects among grounded candidates and bounded search directions without pixel guessing.
    """

    def __init__(self, *, simulated_latency_ms: int = 25, name: str = "system_one_fast") -> None:
        self.name = name
        self.simulated_latency_ms = simulated_latency_ms

    @staticmethod
    def _matches_keywords(cand: CandidateTarget, keywords: list[str]) -> bool:
        haystack = f"{cand.id} {cand.label}".lower()
        return any(kw.lower() in haystack for kw in keywords if kw)

    async def decide(
        self,
        *,
        observation: Observation,
        spec: ControllerSpecification,
        history: list[dict[str, Any]],
    ) -> SystemOneDecision:
        t0 = time.monotonic()
        if self.simulated_latency_ms > 0:
            await asyncio.sleep(self.simulated_latency_ms / 1000.0)

        allowed = set(spec.execution.allowed_actions)
        all_text = " ".join(f"{c.id} {c.label}" for c in observation.candidates).lower()

        # 1. Check if goal appears satisfied (still verified externally by Tier 1/Tier 2 Verifier)
        ver = spec.verification
        ocr_hit = bool(ver.expected_ocr_keywords) and all(
            kw.lower() in all_text for kw in ver.expected_ocr_keywords
        )
        screen_hit = (
            ver.expected_screen is not None
            and observation.metadata.get("screen") == ver.expected_screen
        )
        flag_hit = (
            ver.expected_flag is None
            or bool(observation.metadata.get(ver.expected_flag))
        )
        if "done" in allowed and flag_hit and (ocr_hit or (screen_hit and not ver.expected_ocr_keywords)):
            return SystemOneDecision(
                action="done",
                reason="Completion keywords/screen state detected in current observation.",
                confidence=0.97,
                decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
            )

        # 2. Dismiss blocking popups safely (never touch risk-tagged buttons)
        for cand in observation.candidates:
            if cand.id == "btn_close_popup" and "click_target" in allowed:
                return SystemOneDecision(
                    action="click_target",
                    target_id=cand.id,
                    reason="Blocking promotional popup detected; closing it safely.",
                    confidence=0.98,
                    decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
                )

        # 3. Click matched non-high-risk target candidate in priority order
        if "click_target" in allowed:
            # Prefer action buttons inside target panel before re-clicking map buildings
            non_risk = [c for c in observation.candidates if not c.risk_tag]
            for kw in reversed(spec.target_keywords):
                for cand in non_risk:
                    if kw.lower() in f"{cand.id} {cand.label}".lower():
                        # Skip already-completed buttons
                        if "[已完成]" in cand.label or "[已领取]" in cand.label or "[已领]" in cand.label:
                            continue
                        return SystemOneDecision(
                            action="click_target",
                            target_id=cand.id,
                            reason=f"Target candidate '{cand.id}' matched keyword '{kw}'.",
                            confidence=0.95,
                            decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
                        )

        # 4. If stuck inside a wrong panel, click Back button
        if (
            observation.metadata.get("screen") not in (None, "world_map", ver.expected_screen)
            and "click_target" in allowed
        ):
            back = observation.find_candidate("btn_back")
            if back is not None:
                return SystemOneDecision(
                    action="click_target",
                    target_id=back.id,
                    reason="Currently in non-target panel; returning to world map.",
                    confidence=0.92,
                    decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
                )

        # 5. Bounded exploration search on world map using short-term history
        recent_actions = [h.get("action") for h in history[-4:]]
        sector = observation.metadata.get("sector")
        # If aiming for sector 0 (mail/chest) from east side, swipe_right; otherwise scan east first then west
        prefer_right = any(
            k in spec.objective.lower() for k in ("mail", "邮件", "主城", "宝箱")
        ) and (isinstance(sector, int) and sector > 0)

        if prefer_right and "swipe_right" in allowed:
            return SystemOneDecision(
                action="swipe_right",
                reason="Target belongs to central castle area; panning west (swipe_right).",
                confidence=0.88,
                decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
            )

        # Detect map edge stall from recent history
        hit_east_edge = (
            recent_actions[-1:] == ["swipe_left"]
            and len(history) >= 1
            and "edge" in str(history[-1].get("detail", "")).lower()
        )
        hit_west_edge = (
            recent_actions[-1:] == ["swipe_right"]
            and len(history) >= 1
            and "edge" in str(history[-1].get("detail", "")).lower()
        )

        if hit_east_edge and "swipe_right" in allowed:
            return SystemOneDecision(
                action="swipe_right",
                reason="Reached eastern map edge; reversing bounded search westward.",
                confidence=0.86,
                decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
            )
        if hit_west_edge and "swipe_left" in allowed:
            return SystemOneDecision(
                action="swipe_left",
                reason="Reached western map edge; reversing bounded search eastward.",
                confidence=0.86,
                decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
            )

        # Continue current sweep direction if already sweeping right
        if recent_actions and recent_actions[-1] == "swipe_right" and "swipe_right" in allowed:
            return SystemOneDecision(
                action="swipe_right",
                reason="Continuing bounded westward sweep.",
                confidence=0.84,
                decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
            )

        if "swipe_left" in allowed:
            return SystemOneDecision(
                action="swipe_left",
                reason="Target not visible yet; sweeping world map eastward (swipe_left).",
                confidence=0.85,
                decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
            )

        return SystemOneDecision(
            action="abort",
            reason="No applicable allowed action could advance the objective.",
            confidence=0.7,
            decide_ms=max(1, int((time.monotonic() - t0) * 1000)),
        )


class VlmDecisionModel(DecisionModel):
    """Wraps any multimodal ModelAdapter (e.g. small fast VLM) as a System One policy."""

    def __init__(self, adapter: ModelAdapter, *, name: str = "system_one_vlm") -> None:
        self.adapter = adapter
        self.name = name

    async def decide(
        self,
        *,
        observation: Observation,
        spec: ControllerSpecification,
        history: list[dict[str, Any]],
    ) -> SystemOneDecision:
        t0 = time.monotonic()
        prompt = (
            f"Objective: {spec.objective}\n"
            f"Instructions: {spec.instructions}\n"
            f"Allowed actions: {spec.execution.allowed_actions}\n"
            f"Rubrics: {spec.rubrics}\n"
            f"Recent history: {history[-5:]}\n"
            f"{observation.to_compact_text()}"
        )
        decision, _ = await self.adapter.generate_structured(
            [
                Message.system("You are a fast System One visual game controller. Output JSON."),
                Message.user(prompt, image_refs=[observation.screenshot_ref]),
            ],
            SystemOneDecision,
        )
        decision.decide_ms = max(1, int((time.monotonic() - t0) * 1000))
        return decision
