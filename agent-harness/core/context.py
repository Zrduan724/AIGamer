from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

from core.config import ContextConfig
from core.session import Session, SessionEvent
from models.base import ContentPart, Message


class ContextTransform(Protocol):
    """Pluggable context policy transform for domain-specific projection rules."""

    def apply(self, messages: list[Message], session: Session) -> list[Message]: ...


@dataclass
class ContextMetrics:
    total_events: int = 0
    projected_messages: int = 0
    retained_images: int = 0
    folded_images: int = 0
    compacted_events: int = 0
    static_prefix_messages: int = 0
    estimated_tokens: int = 0


def _estimate_tokens(messages: list[Message]) -> int:
    total = 0
    for m in messages:
        total += max(4, len(m.text) // 4)
        for p in m.parts:
            if p.type in ("image_ref", "image_base64"):
                total += 256
    return total


def default_event_summarizer(events: list[SessionEvent], *, max_lines: int = 8) -> str:
    """Bounded deterministic local summarizer for old session turns during long-horizon compaction."""
    tool_counts: dict[str, int] = {}
    tool_ok = 0
    tool_err = 0
    highlights: list[str] = []
    for evt in events:
        if evt.kind == "user":
            highlights.append(f"- Goal: {evt.message.text[:100]}")
        elif evt.kind == "tool_result":
            ok = evt.metadata.get("ok", True)
            if ok:
                tool_ok += 1
            else:
                tool_err += 1
            tname = str(evt.metadata.get("tool_name", evt.message.tool_name or "tool"))
            tool_counts[tname] = tool_counts.get(tname, 0) + 1
            if not ok:
                highlights.append(f"- Err({tname}): {evt.message.text.replace(chr(10), ' ')[:80]}")

    recent_tail: list[str] = []
    for evt in events[-4:]:
        if evt.kind == "tool_result":
            tname = str(evt.metadata.get("tool_name", evt.message.tool_name or "tool"))
            first_line = evt.message.text.splitlines()[0][:90] if evt.message.text else ""
            recent_tail.append(f"- Recent {tname}: {first_line}")

    counts_str = ", ".join(f"{k}×{v}" for k, v in sorted(tool_counts.items()))
    lines = [
        f"[Compacted segment: {len(events)} earlier events | tools: {counts_str or 'none'} | ok={tool_ok}, err={tool_err}]"
    ]
    lines.extend((highlights + recent_tail)[:max_lines])
    return "\n".join(lines)


class ContextEngine:
    """
    Projects raw Session event streams into model-ready messages with:
    1. Stable cache-friendly static prefix (system instructions + domain rules + memory context)
    2. Visual sliding window (keep last N raw image frames, fold older frames into text refs)
    3. Long-horizon history compaction (bounded input tokens across 50+ steps)
    4. Pluggable domain transforms
    """

    def __init__(
        self,
        *,
        system_prompt: str,
        static_rules: str = "",
        config: ContextConfig | None = None,
        summarizer: Callable[[list[SessionEvent]], str] | None = None,
        transforms: list[ContextTransform] | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.static_rules = static_rules
        self.config = config or ContextConfig()
        self._summarizer = summarizer or default_event_summarizer
        self._transforms: list[ContextTransform] = list(transforms or [])
        self.history_metrics: list[ContextMetrics] = []

    def add_transform(self, transform: ContextTransform) -> None:
        self._transforms.append(transform)

    def build(
        self,
        session: Session,
        *,
        memory_context: str = "",
    ) -> list[Message]:
        messages: list[Message] = []
        cache_flag = self.config.enable_prompt_cache_layout

        # 1. Fixed static prefix for maximum Prompt Caching hit rate
        static_blocks = [self.system_prompt]
        if self.static_rules:
            static_blocks.append(self.static_rules)
        messages.append(Message.system("\n\n".join(static_blocks), cache=cache_flag))
        static_prefix_count = 1

        if memory_context:
            messages.append(
                Message.system(f"[Relevant Memory & Knowledge]\n{memory_context}", cache=False)
            )

        # 2. Long-horizon compaction when raw event count exceeds threshold
        raw_events = list(session.events)
        compacted_count = 0
        if len(raw_events) > self.config.compact_threshold_messages:
            cut = max(1, len(raw_events) - self.config.keep_recent_messages)
            # Keep initial user goal intact if possible; advance `cut` past any orphaned
            # leading `tool_result` events so every retained tool_result has its matching
            # assistant tool_use call in the active slice (required by Anthropic/Gemini APIs).
            head = raw_events[:1] if raw_events[0].kind == "user" else []
            while cut < len(raw_events) and raw_events[cut].kind == "tool_result":
                cut += 1
            middle = raw_events[len(head) : cut]
            tail = raw_events[cut:]
            compacted_count = len(middle)
            if middle:
                summary_text = self._summarizer(middle)
                messages.append(Message.system(summary_text, cache=False))
            active_events = head + tail
        else:
            active_events = raw_events

        # Also include any persisted summaries from prior resumed checkpoints
        for summary in session.compacted_summaries[-3:]:
            messages.append(Message.system(summary, cache=False))

        # 3. Visual sliding window: keep only the newest `max_image_frames` raw images
        projected_events = [e.message.model_copy(deep=True) for e in active_events]
        retained_images, folded_images = self._apply_visual_window(
            projected_events,
            max_frames=self.config.max_image_frames,
        )
        messages.extend(projected_events)

        # 4. Domain-specific context transforms
        for transform in self._transforms:
            messages = transform.apply(messages, session)

        # 5. Record metrics for Token growth curve analysis (Phase 4)
        metrics = ContextMetrics(
            total_events=len(raw_events),
            projected_messages=len(messages),
            retained_images=retained_images,
            folded_images=folded_images,
            compacted_events=compacted_count,
            static_prefix_messages=static_prefix_count,
            estimated_tokens=_estimate_tokens(messages),
        )
        self.history_metrics.append(metrics)
        return messages

    @staticmethod
    def _apply_visual_window(
        messages: list[Message],
        *,
        max_frames: int,
    ) -> tuple[int, int]:
        """Keep at most `max_frames` newest image_ref parts; fold older ones into text summaries."""
        image_positions: list[tuple[int, int]] = []
        for mi, msg in enumerate(messages):
            for pi, part in enumerate(msg.parts):
                if part.type in ("image_ref", "image_base64"):
                    image_positions.append((mi, pi))

        if max_frames <= 0:
            keep_set: set[tuple[int, int]] = set()
        else:
            keep_set = set(image_positions[-max_frames:])

        retained = 0
        folded = 0
        for mi, msg in enumerate(messages):
            new_parts: list[ContentPart] = []
            for pi, part in enumerate(msg.parts):
                if part.type in ("image_ref", "image_base64"):
                    if (mi, pi) in keep_set:
                        new_parts.append(part)
                        retained += 1
                    else:
                        ref = part.image_ref or "<inline-image>"
                        new_parts.append(
                            ContentPart.from_text(
                                f"[Historical frame folded: screenshot_ref={ref}]"
                            )
                        )
                        folded += 1
                else:
                    new_parts.append(part)
            msg.parts = new_parts
        return retained, folded
