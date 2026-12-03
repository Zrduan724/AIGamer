from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from core.events import now_ms


class CandidateTarget(BaseModel):
    id: str
    label: str
    bbox: tuple[int, int, int, int]
    center: tuple[int, int]
    source: Literal["ocr", "template", "vlm_grounding"]
    confidence: float = 1.0
    risk_tag: str | None = None


class Observation(BaseModel):
    screenshot_ref: str
    resolution: tuple[int, int]
    timestamp_ms: int = Field(default_factory=now_ms)
    candidates: list[CandidateTarget] = Field(default_factory=list)
    capture_ms: int = 0
    grounding_ms: int = 0
    screen_summary: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)

    def find_candidate(self, query: str) -> CandidateTarget | None:
        q = query.lower().strip()
        for c in self.candidates:
            if c.id.lower() == q:
                return c
        for c in self.candidates:
            if q in c.label.lower() or q in c.id.lower():
                return c
        return None

    def find_at_point(self, x: int, y: int) -> CandidateTarget | None:
        for c in reversed(self.candidates):
            x1, y1, x2, y2 = c.bbox
            if x1 <= x <= x2 and y1 <= y <= y2:
                return c
        return None

    def to_compact_text(self) -> str:
        lines = [
            f"Observation(ref={self.screenshot_ref}, res={self.resolution[0]}x{self.resolution[1]}, "
            f"capture={self.capture_ms}ms, grounding={self.grounding_ms}ms)"
        ]
        if self.screen_summary:
            lines.append(f"Screen: {self.screen_summary}")
        if self.candidates:
            lines.append("Interactive candidates:")
            for c in self.candidates:
                risk = f" [RISK:{c.risk_tag}]" if c.risk_tag else ""
                lines.append(
                    f"  - {c.id}: '{c.label}' center={c.center} bbox={c.bbox} ({c.source}, conf={c.confidence:.2f}){risk}"
                )
        return "\n".join(lines)
