from __future__ import annotations

import hashlib
from typing import Any

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import SubLoopExecutor, SubLoopStepOutcome
from domains.game.controller.decision_model import DecisionModel
from domains.game.controller.specification import ControllerSpecification
from domains.game.controller.verifier import TwoTierVerifier
from domains.game.env.android import GameEnvironment
from domains.game.perception.grounding import PerceptionPipeline
from domains.game.perception.observation import Observation
from domains.game.policies.rules import HIGH_RISK_KEYWORDS, HIGH_RISK_TAGS


class DynamicVisualController(SubLoopExecutor):
    """
    System One Closed-loop Visual Controller implementing core.subloop.SubLoopExecutor.
    Combines:
    - High-speed frame capture + Coordinate Grounding (PerceptionPipeline)
    - Fast Decision Model (DecisionModel)
    - Hard action whitelist & high-risk safety boundaries
    - Progress & loop / stall detection (fingerprint + oscillation detection)
    - Two-tier completion verification (Tier 1 deterministic + Tier 2 VLM fallback)
    """

    name = "dynamic_visual_controller"

    def __init__(
        self,
        *,
        spec: ControllerSpecification,
        env: GameEnvironment,
        perception: PerceptionPipeline,
        decision_model: DecisionModel,
        verifier: TwoTierVerifier | None = None,
    ) -> None:
        self.spec = spec
        self.env = env
        self.perception = perception
        self.decision_model = decision_model
        self.verifier = verifier or TwoTierVerifier()
        self.history: list[dict[str, Any]] = []
        self.last_observation: Observation | None = None
        self._no_progress_streak = 0
        self._state_fingerprints: list[str] = []

    @staticmethod
    def _fingerprint(obs: Observation) -> str:
        raw = f"{obs.screenshot_ref}|{obs.screen_summary}|{[c.id for c in obs.candidates]}"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]

    def _is_high_risk_target(self, obs: Observation, target_id: str | None) -> str | None:
        if not target_id:
            return None
        cand = obs.find_candidate(target_id)
        if cand is None:
            return None
        if cand.risk_tag in HIGH_RISK_TAGS:
            return f"Blocked high-risk target {cand.id} ({cand.risk_tag})"
        low = cand.label.lower()
        for kw in HIGH_RISK_KEYWORDS:
            if kw in low:
                return f"Blocked high-risk label '{cand.label}'"
        return None

    async def step(
        self,
        step_index: int,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> SubLoopStepOutcome:
        cancel.raise_if_cancelled()

        # 1. Capture + Grounding
        obs = await self.perception.observe()
        self.last_observation = obs
        fp_before = self._fingerprint(obs)

        # 2. Fast System One Decision
        decision = await self.decision_model.decide(
            observation=obs,
            spec=self.spec,
            history=self.history[-5:],
        )

        # 3. Validate action against spec whitelist
        if decision.action not in self.spec.execution.allowed_actions:
            tracer.emit(
                "controller.step",
                parent_span_id=parent_span_id,
                step=step_index,
                action=decision.action,
                status="invalid_action",
                reason=f"Action '{decision.action}' outside allowed_actions",
                screenshot_ref=obs.screenshot_ref,
                timings_ms={
                    "capture": obs.capture_ms,
                    "grounding": obs.grounding_ms,
                    "decide": decision.decide_ms,
                    "exec": 0,
                },
            )
            return SubLoopStepOutcome(
                status="escalate",
                action=decision.action,
                reason=f"invalid_action:{decision.action}",
                screenshot_ref=obs.screenshot_ref,
            )

        # 4. Handle terminal proposals
        if decision.action == "done":
            tracer.emit(
                "controller.step",
                parent_span_id=parent_span_id,
                step=step_index,
                action="done",
                reason=decision.reason,
                confidence=decision.confidence,
                screenshot_ref=obs.screenshot_ref,
                timings_ms={
                    "capture": obs.capture_ms,
                    "grounding": obs.grounding_ms,
                    "decide": decision.decide_ms,
                    "exec": 0,
                },
            )
            return SubLoopStepOutcome(
                status="done",
                action="done",
                reason=decision.reason,
                screenshot_ref=obs.screenshot_ref,
            )

        if decision.action == "abort":
            tracer.emit(
                "controller.step",
                parent_span_id=parent_span_id,
                step=step_index,
                action="abort",
                reason=decision.reason,
                screenshot_ref=obs.screenshot_ref,
                timings_ms={
                    "capture": obs.capture_ms,
                    "grounding": obs.grounding_ms,
                    "decide": decision.decide_ms,
                    "exec": 0,
                },
            )
            return SubLoopStepOutcome(
                status="abort",
                action="abort",
                reason=decision.reason or "controller_abort",
                screenshot_ref=obs.screenshot_ref,
            )

        # 5. Execute allowed action with hard safety check
        w, h = obs.resolution
        cx, cy = w // 2, h // 2
        dx, dy = w // 3, h // 4

        if decision.action == "click_target":
            risk_reason = self._is_high_risk_target(obs, decision.target_id)
            if risk_reason is not None:
                tracer.emit(
                    "permission.denied",
                    parent_span_id=parent_span_id,
                    step=step_index,
                    action="click_target",
                    target_id=decision.target_id,
                    reason=risk_reason,
                )
                return SubLoopStepOutcome(
                    status="escalate",
                    action="click_target",
                    reason=f"safety_guard:{risk_reason}",
                    screenshot_ref=obs.screenshot_ref,
                )
            cand = obs.find_candidate(decision.target_id or "") if decision.target_id else None
            if cand is None:
                return SubLoopStepOutcome(
                    status="escalate",
                    action="click_target",
                    reason=f"target_not_grounded:{decision.target_id}",
                    screenshot_ref=obs.screenshot_ref,
                )
            exec_res = await self.env.click(cand.center[0], cand.center[1])
        elif decision.action == "swipe_left":
            exec_res = await self.env.swipe(cx + dx, cy, cx - dx, cy)
        elif decision.action == "swipe_right":
            exec_res = await self.env.swipe(cx - dx, cy, cx + dx, cy)
        elif decision.action == "swipe_up":
            exec_res = await self.env.swipe(cx, cy + dy, cx, cy - dy)
        elif decision.action == "swipe_down":
            exec_res = await self.env.swipe(cx, cy - dy, cx, cy + dy)
        elif decision.action == "wait":
            exec_res = await self.env.wait(0.3)
        else:
            return SubLoopStepOutcome(
                status="escalate",
                action=decision.action,
                reason=f"unhandled_action:{decision.action}",
                screenshot_ref=obs.screenshot_ref,
            )

        timings = {
            "capture": obs.capture_ms,
            "grounding": obs.grounding_ms,
            "decide": decision.decide_ms,
            "exec": exec_res.exec_ms,
        }
        tracer.emit(
            "controller.step",
            parent_span_id=parent_span_id,
            step=step_index,
            action=decision.action,
            target_id=decision.target_id,
            reason=decision.reason,
            detail=exec_res.detail,
            confidence=decision.confidence,
            screenshot_ref=obs.screenshot_ref,
            timings_ms=timings,
        )

        self.history.append(
            {
                "step": step_index,
                "action": decision.action,
                "target_id": decision.target_id,
                "detail": exec_res.detail,
                "fingerprint": fp_before,
            }
        )

        # 6. Progress & stall / oscillation detection
        if self._state_fingerprints and self._state_fingerprints[-1] == fp_before:
            self._no_progress_streak += 1
        else:
            self._no_progress_streak = 0
        self._state_fingerprints.append(fp_before)

        # Detect 2-state oscillation (A -> B -> A -> B)
        oscillating = (
            len(self._state_fingerprints) >= 4
            and self._state_fingerprints[-1] == self._state_fingerprints[-3]
            and self._state_fingerprints[-2] == self._state_fingerprints[-4]
            and self._state_fingerprints[-1] != self._state_fingerprints[-2]
        )

        if self._no_progress_streak >= self.spec.execution.max_no_progress_steps:
            return SubLoopStepOutcome(
                status="escalate",
                action=decision.action,
                reason="no_progress_stall",
                screenshot_ref=obs.screenshot_ref,
                timings_ms=timings,
            )
        if oscillating and len(self._state_fingerprints) >= 6:
            return SubLoopStepOutcome(
                status="escalate",
                action=decision.action,
                reason="oscillation_loop_detected",
                screenshot_ref=obs.screenshot_ref,
                timings_ms=timings,
            )

        return SubLoopStepOutcome(
            status="continue",
            action=decision.action,
            summary=exec_res.detail,
            screenshot_ref=obs.screenshot_ref,
            timings_ms=timings,
        )

    async def verify_completion(
        self,
        last_outcome: SubLoopStepOutcome,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> tuple[bool, str, str]:
        obs = self.last_observation or await self.perception.observe()
        return await self.verifier.verify(self.spec, obs)
