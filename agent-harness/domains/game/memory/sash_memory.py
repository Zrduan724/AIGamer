from __future__ import annotations

import hashlib
import time
from typing import Any, Literal

from pydantic import BaseModel, Field

from core.session import Session
from models.base import ContentPart, Message


class VisualMilestone(BaseModel):
    """
    One Upper-Sash episodic visual milestone promoted at a Meeting Rail boundary
    (inspired by Lumine 2 SASH, arXiv:2612.02332).

    Retains the exact decision-point screenshot alongside compact decision/outcome
    metadata so long-horizon plans never lose key visual anchors to high-frequency noise.
    """

    milestone_id: int
    stage: str
    scene: str
    trigger: Literal["initial", "scene_change", "stage_done", "escalation", "plan_update"]
    summary: str
    screenshot_ref: str
    created_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


class PlanStep(BaseModel):
    id: str
    title: str
    status: Literal["pending", "in_progress", "completed", "skipped"] = "pending"
    notes: str = ""


class WorkingState(BaseModel):
    """Layer 1 Working Memory: current scene, explicit checklist, and anti-loop trackers."""

    current_scene: str = "unknown"
    plan: list[PlanStep] = Field(default_factory=list)
    active_segment_start_event_idx: int = 0
    milestones: list[VisualMilestone] = Field(default_factory=list)
    recent_action_signatures: list[str] = Field(default_factory=list)
    recent_frame_hashes: list[str] = Field(default_factory=list)
    consecutive_no_change: int = 0
    guardrail_warning: str = ""
    notes: list[str] = Field(default_factory=list)

    def render_compact_text(self) -> str:
        lines = [f"[Working State] current_scene={self.current_scene}"]
        if self.plan:
            lines.append("Plan Checklist:")
            icon = {"completed": "[x]", "in_progress": "[>]", "pending": "[ ]", "skipped": "[-]"}
            for p in self.plan:
                note = f" ({p.notes})" if p.notes else ""
                lines.append(f"  {icon[p.status]} {p.id}: {p.title}{note}")
        if self.notes:
            lines.append("Recent Notes: " + " | ".join(self.notes[-4:]))
        if self.guardrail_warning:
            lines.append(f"[ANTI-LOOP GUARDRAIL] {self.guardrail_warning}")
        return "\n".join(lines)


class SashMemoryManager:
    """
    Manages the two-timescale SASH visual memory inside `session.state["sash"]`:

    - Upper Sash (sliding window, capacity = `max_upper_milestones`):
        Promoted key visual milestones (initial frame, scene switches, stage completions,
        escalations/failures) with their actual screenshot refs.
    - Meeting Rail (promotion + sawtooth reset):
        When a stage finishes or scene transitions, promotes the terminal frame into
        Upper Sash and advances `active_segment_start_event_idx` so older transitional
        images in Lower Sash are dropped immediately.
    - Anti-loop Guardrail:
        Tracks (action_signature, frame_hash) pairs across consecutive turns and injects
        a reflection prompt whenever identical calls produce unchanged screens.
    """

    STATE_KEY = "sash_working_state"

    def __init__(
        self,
        *,
        max_upper_milestones: int = 5,
        max_lower_frames: int = 2,
    ) -> None:
        self.max_upper_milestones = max_upper_milestones
        self.max_lower_frames = max_lower_frames

    def get_state(self, session_state: dict[str, Any]) -> WorkingState:
        raw = session_state.get(self.STATE_KEY)
        if isinstance(raw, WorkingState):
            return raw
        if isinstance(raw, dict):
            ws = WorkingState.model_validate(raw)
        else:
            ws = WorkingState()
        session_state[self.STATE_KEY] = ws
        return ws

    def promote_milestone(
        self,
        session_state: dict[str, Any],
        *,
        stage: str,
        scene: str,
        trigger: Literal["initial", "scene_change", "stage_done", "escalation", "plan_update"],
        summary: str,
        screenshot_ref: str,
        current_event_count: int,
        sawtooth_reset: bool = True,
    ) -> VisualMilestone:
        ws = self.get_state(session_state)
        ws.current_scene = scene or ws.current_scene
        next_id = (ws.milestones[-1].milestone_id + 1) if ws.milestones else 1
        ms = VisualMilestone(
            milestone_id=next_id,
            stage=stage,
            scene=ws.current_scene,
            trigger=trigger,
            summary=summary,
            screenshot_ref=screenshot_ref,
        )
        ws.milestones.append(ms)
        if len(ws.milestones) > self.max_upper_milestones:
            # Always keep milestone #1 (initial task anchor) if capacity >= 2, slide out oldest after it
            if self.max_upper_milestones >= 2 and ws.milestones[0].trigger == "initial":
                ws.milestones.pop(1)
            else:
                ws.milestones.pop(0)
        if sawtooth_reset:
            ws.active_segment_start_event_idx = current_event_count
        return ms

    def update_plan(
        self,
        session_state: dict[str, Any],
        *,
        steps: list[dict[str, Any]],
        current_scene: str | None = None,
        note: str = "",
    ) -> WorkingState:
        ws = self.get_state(session_state)
        ws.plan = [PlanStep.model_validate(s) for s in steps]
        if current_scene:
            ws.current_scene = current_scene
        if note:
            ws.notes.append(note)
            if len(ws.notes) > 10:
                del ws.notes[:-10]
        return ws

    def record_turn_feedback(
        self,
        session_state: dict[str, Any],
        *,
        action_signature: str,
        frame_bytes: bytes | None = None,
    ) -> str:
        """Detect repeated identical actions or frozen screens; returns guardrail warning if triggered."""
        ws = self.get_state(session_state)
        fhash = hashlib.sha1(frame_bytes).hexdigest()[:12] if frame_bytes else ""

        same_action = bool(ws.recent_action_signatures and ws.recent_action_signatures[-1] == action_signature)
        same_frame = bool(fhash and ws.recent_frame_hashes and ws.recent_frame_hashes[-1] == fhash)

        if same_action and same_frame:
            ws.consecutive_no_change += 1
        elif same_frame and action_signature != "observe_screen":
            ws.consecutive_no_change += 1
        else:
            ws.consecutive_no_change = 0
            ws.guardrail_warning = ""

        ws.recent_action_signatures.append(action_signature)
        if len(ws.recent_action_signatures) > 8:
            del ws.recent_action_signatures[:-8]
        if fhash:
            ws.recent_frame_hashes.append(fhash)
            if len(ws.recent_frame_hashes) > 8:
                del ws.recent_frame_hashes[:-8]

        if ws.consecutive_no_change >= 2:
            ws.guardrail_warning = (
                f"Detected {ws.consecutive_no_change} consecutive turns with unchanged screen "
                f"after `{action_signature}`. Change strategy: check for blocking popups, "
                "re-examine visible targets, or try a different tool/path."
            )
        return ws.guardrail_warning


class SashContextTransform:
    """
    ContextTransform that implements SASH two-timescale visual memory layout on top of ContextEngine:

      1. Protected Static Prefix (System prompt + static rules) -> untouched for prompt cache hits.
      2. Upper Sash (Visual Milestones): injected right after the static prefix as stable
         multimodal anchor messages with actual decision-point screenshots.
      3. Working State + Scene Topology Hint: compact dynamic status block.
      4. Lower Sash (Current Segment): retains raw images ONLY for the newest `max_lower_frames`
         events after `active_segment_start_event_idx`; older transitional frames are folded to text.
    """

    def __init__(
        self,
        *,
        sash_manager: SashMemoryManager,
        topology_lookup: Any | None = None,
        max_tool_text_chars: int = 1200,
    ) -> None:
        self.sash_manager = sash_manager
        self.topology_lookup = topology_lookup
        self.max_tool_text_chars = max_tool_text_chars

    def apply(self, messages: list[Message], session: Session) -> list[Message]:
        ws = self.sash_manager.get_state(session.state)

        # Split leading system prefix from conversation turns
        prefix: list[Message] = []
        body: list[Message] = []
        in_prefix = True
        for m in messages:
            if in_prefix and m.role == "system":
                prefix.append(m)
            else:
                in_prefix = False
                body.append(m)

        # Build Upper Sash milestone block (stable within a stage -> prompt-cache friendly)
        upper_messages: list[Message] = []
        if ws.milestones:
            parts: list[ContentPart] = [
                ContentPart.from_text(
                    "[SASH Upper Sash · Visual Decision Milestones]\n"
                    "These preserved screenshots record key scene transitions, completions, and escalations:"
                )
            ]
            for ms in ws.milestones:
                parts.append(
                    ContentPart.from_text(
                        f"- Milestone #{ms.milestone_id} [{ms.trigger} | scene={ms.scene} | stage={ms.stage}]: {ms.summary}"
                    )
                )
                parts.append(
                    ContentPart.from_image_ref(
                        ms.screenshot_ref,
                        mime_type="image/jpeg" if ms.screenshot_ref.endswith(".jpg") else "image/png",
                        sash="upper",
                        milestone_id=ms.milestone_id,
                    )
                )
            upper_messages.append(Message(role="user", parts=parts, metadata={"sash": "upper"}))

        # Dynamic Working State + Scene-matched Semantic Topology Memory
        dynamic_blocks = [ws.render_compact_text()]
        if self.topology_lookup is not None:
            scene_kb = self.topology_lookup(ws.current_scene, session.task)
            if scene_kb:
                dynamic_blocks.append(scene_kb)
        working_msg = Message.system("\n\n".join(dynamic_blocks), cache=False)

        # Apply Lower Sash sawtooth + sliding cap on body images and trim verbose tool text
        lower_image_positions: list[tuple[int, int]] = []
        for mi, m in enumerate(body):
            for pi, p in enumerate(m.parts):
                if p.type in ("image_ref", "image_base64"):
                    lower_image_positions.append((mi, pi))

        keep_lower = set(lower_image_positions[-self.sash_manager.max_lower_frames :]) if self.sash_manager.max_lower_frames > 0 else set()
        cleaned_body: list[Message] = []
        for mi, m in enumerate(body):
            cloned = m.model_copy(deep=True)
            new_parts: list[ContentPart] = []
            for pi, p in enumerate(cloned.parts):
                if p.type in ("image_ref", "image_base64"):
                    if (mi, pi) in keep_lower:
                        new_parts.append(p)
                    else:
                        ref = p.image_ref or "<inline>"
                        new_parts.append(ContentPart.from_text(f"[Lower-sash frame folded: {ref}]"))
                elif p.type == "text" and p.text is not None and cloned.role == "tool" and len(p.text) > self.max_tool_text_chars:
                    new_parts.append(
                        ContentPart.from_text(p.text[: self.max_tool_text_chars] + "\n...[truncated]")
                    )
                else:
                    new_parts.append(p)
            cloned.parts = new_parts
            cleaned_body.append(cloned)

        return prefix + upper_messages + [working_msg] + cleaned_body
