from __future__ import annotations

import time
from typing import Protocol

from domains.game.env.android import GameEnvironment
from domains.game.env.capture import FrameCaptureResult
from domains.game.perception.observation import CandidateTarget, Observation
from storage.blob_store import BlobStore


class GroundingDetector(Protocol):
    """Pluggable detector (OCR, template matching, VLM grounding, or simulator UI inspector)."""

    def detect(self, frame: FrameCaptureResult, env: GameEnvironment | None = None) -> list[CandidateTarget]: ...


class SimulatorOcrGroundingDetector:
    """Extracts OCR/UI candidate targets with bounding boxes & centers from environment metadata."""

    def detect(self, frame: FrameCaptureResult, env: GameEnvironment | None = None) -> list[CandidateTarget]:
        if env is None:
            return []
        raw_elements = env.inspect_ui_elements()
        targets: list[CandidateTarget] = []
        for idx, el in enumerate(raw_elements):
            bbox = tuple(int(v) for v in el["bbox"])
            center = tuple(int(v) for v in el["center"])
            targets.append(
                CandidateTarget(
                    id=str(el.get("id") or f"som_{idx:02d}"),
                    label=str(el.get("label", "")),
                    bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
                    center=(center[0], center[1]),
                    source="ocr",
                    confidence=0.98,
                    risk_tag=el.get("risk_tag"),
                )
            )
        return targets


class TemplateRuleGroundingDetector:
    """Optional template matcher for static known UI regions (e.g., Back button, Popup Close X)."""

    def __init__(self, templates: list[CandidateTarget] | None = None) -> None:
        self.templates = list(templates or [])

    def detect(self, frame: FrameCaptureResult, env: GameEnvironment | None = None) -> list[CandidateTarget]:
        return [t.model_copy(deep=True) for t in self.templates]


class PerceptionPipeline:
    """
    Captures a frame, persists the PNG to BlobStore, runs Grounding detectors,
    and returns a structured Observation decoupled from pixel action execution.
    """

    def __init__(
        self,
        env: GameEnvironment,
        blob_store: BlobStore,
        detectors: list[GroundingDetector] | None = None,
    ) -> None:
        self.env = env
        self.blob_store = blob_store
        self.detectors: list[GroundingDetector] = (
            list(detectors) if detectors is not None else [SimulatorOcrGroundingDetector()]
        )

    async def observe(self) -> Observation:
        frame = await self.env.capture_frame()
        screenshot_ref = self.blob_store.put_bytes(frame.png_bytes, ext="png")

        t0 = time.monotonic()
        candidates: list[CandidateTarget] = []
        seen_ids: set[str] = set()
        for det in self.detectors:
            for cand in det.detect(frame, self.env):
                if cand.id not in seen_ids:
                    seen_ids.add(cand.id)
                    candidates.append(cand)
        grounding_ms = max(1, int((time.monotonic() - t0) * 1000))

        state = self.env.inspect_screen_state()
        screen_summary = ""
        if state:
            screen_summary = (
                f"screen={state.get('screen')}, sector={state.get('sector')}, "
                f"popup={state.get('popup_active')}"
            )

        return Observation(
            screenshot_ref=screenshot_ref,
            resolution=frame.resolution,
            candidates=candidates,
            capture_ms=frame.capture_ms,
            grounding_ms=grounding_ms,
            screen_summary=screen_summary,
            metadata={"backend": frame.backend, **state},
        )
