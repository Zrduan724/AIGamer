from __future__ import annotations

from pydantic import BaseModel

from domains.game.controller.specification import ControllerSpecification
from domains.game.perception.observation import Observation
from models.base import Message, ModelAdapter


class VlmVerificationVerdict(BaseModel):
    passed: bool
    reason: str


class TwoTierVerifier:
    """
    Two-tier termination verifier (Section 05 Key Design C):
    - Tier 1 (Deterministic, priority): OCR keywords + screen state features + state flags.
    - Tier 2 (Lightweight VLM fallback): invoked only once when open-ended objectives need review.
    """

    def __init__(self, vlm_adapter: ModelAdapter | None = None) -> None:
        self.vlm_adapter = vlm_adapter

    async def verify(
        self,
        spec: ControllerSpecification,
        observation: Observation,
    ) -> tuple[bool, str, str]:
        ver = spec.verification
        all_ocr = " ".join(f"{c.id} {c.label}" for c in observation.candidates).lower()

        has_tier1_rules = bool(
            ver.expected_ocr_keywords or ver.expected_screen or ver.expected_flag
        )
        if has_tier1_rules:
            checks: list[tuple[str, bool]] = []
            if ver.expected_ocr_keywords:
                matched = [
                    kw for kw in ver.expected_ocr_keywords if kw.lower() in all_ocr
                ]
                checks.append(
                    (
                        f"ocr({matched}/{ver.expected_ocr_keywords})",
                        len(matched) == len(ver.expected_ocr_keywords),
                    )
                )
            if ver.expected_screen is not None:
                actual_screen = observation.metadata.get("screen")
                checks.append(
                    (
                        f"screen({actual_screen}=={ver.expected_screen})",
                        actual_screen == ver.expected_screen,
                    )
                )
            if ver.expected_flag is not None:
                actual_flag = bool(observation.metadata.get(ver.expected_flag))
                checks.append((f"flag({ver.expected_flag}={actual_flag})", actual_flag))

            all_passed = all(ok for _, ok in checks)
            detail = "; ".join(label for label, _ in checks)
            if all_passed:
                return True, "deterministic_ocr", f"Tier 1 verified: {detail}"
            # If deterministic checks explicitly fail and VLM fallback isn't applicable, reject false done
            if not ver.allow_vlm_fallback or self.vlm_adapter is None:
                return False, "deterministic_ocr", f"Tier 1 failed: {detail}"

        # Tier 2: Lightweight VLM fallback for open-ended verification
        if self.vlm_adapter is not None and ver.allow_vlm_fallback:
            verdict, _ = await self.vlm_adapter.generate_structured(
                [
                    Message.system("Verify whether the game screen satisfies the completion criteria."),
                    Message.user(
                        f"Success criterion: {ver.success}\n{observation.to_compact_text()}",
                        image_refs=[observation.screenshot_ref],
                    ),
                ],
                VlmVerificationVerdict,
            )
            return verdict.passed, "vlm_fallback", f"Tier 2 VLM: {verdict.reason}"

        return False, "unverified", "No deterministic rules matched and no VLM verifier attached"
