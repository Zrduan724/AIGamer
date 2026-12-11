from __future__ import annotations

import hashlib
import time
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from core.session import Session
from models.base import ContentPart, Message


def compute_perceptual_signature(bgr_or_jpeg: np.ndarray | bytes) -> list[int]:
    """
    Compute a compact 16x16 quantized grayscale signature (256 ints in [0..255]).

    Unlike SHA-1 on raw JPEG bytes, this ignores minor HUD countdown ticks, torch
    flicker, and idle NPC jitter while capturing real spatial / panel changes.
    """
    if isinstance(bgr_or_jpeg, (bytes, bytearray)):
        arr = np.frombuffer(bgr_or_jpeg, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            # Fallback if synthetic non-JPEG bytes are passed in unit tests
            digest = hashlib.sha1(bgr_or_jpeg).digest()
            return [int(b) for b in digest] * 12 + [int(b) for b in digest[:16]]
    else:
        img = (
            cv2.cvtColor(bgr_or_jpeg, cv2.COLOR_BGR2GRAY)
            if bgr_or_jpeg.ndim == 3
            else bgr_or_jpeg
        )
    small = cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA)
    return [int(v) for v in small.flatten().tolist()]


def signature_mad(sig_a: list[int], sig_b: list[int]) -> float:
    """Mean absolute luminance difference between two perceptual signatures (0..255)."""
    if not sig_a or not sig_b or len(sig_a) != len(sig_b):
        return 255.0
    return sum(abs(a - b) for a, b in zip(sig_a, sig_b)) / float(len(sig_a))


class VisualMilestone(BaseModel):
    """
    One Upper-Sash episodic visual milestone promoted at a Meeting Rail boundary
    (inspired by Lumine 2 SASH, arXiv:2612.02332).

    Retains the exact decision-point screenshot alongside compact decision/outcome
    metadata and perceptual signature for diversity-aware retention.
    """

    milestone_id: int
    stage: str
    scene: str
    trigger: Literal[
        "initial",
        "scene_change",
        "stage_done",
        "escalation",
        "novel_region",
        "transient_peak",
        "plan_update",
    ]
    summary: str
    s2_observation: str = ""
    screenshot_ref: str
    sig: list[int] = Field(default_factory=list)
    created_event_idx: int = 0
    created_ms: int = Field(default_factory=lambda: int(time.time() * 1000))


class PlanStep(BaseModel):
    id: str
    title: str
    status: Literal["pending", "in_progress", "completed", "skipped"] = "pending"
    notes: str = ""


class WorkingState(BaseModel):
    """Layer 1 Working Memory: current scene, explicit checklist, stage summaries, and anti-loop trackers."""

    current_scene: str = "unknown"
    plan: list[PlanStep] = Field(default_factory=list)
    active_segment_start_event_idx: int = 0
    stage_summaries: list[str] = Field(default_factory=list)
    milestones: list[VisualMilestone] = Field(default_factory=list)
    recent_action_signatures: list[str] = Field(default_factory=list)
    recent_frame_sigs: list[list[int]] = Field(default_factory=list)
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
        if self.stage_summaries:
            lines.append("Completed Segments (Sawtooth Folded):")
            for s in self.stage_summaries[-4:]:
                lines.append(f"  - {s}")
        if self.notes:
            lines.append("Recent Notes: " + " | ".join(self.notes[-4:]))
        if self.guardrail_warning:
            lines.append(f"[ANTI-LOOP GUARDRAIL] {self.guardrail_warning}")
        return "\n".join(lines)


class SashMemoryManager:
    """
    Manages the two-timescale SASH visual memory inside `session.state["sash_working_state"]`:

    1. **Upper Sash (diversity-preserving visual milestones, default cap 6)**:
       Stores key spatial/UI anchors (`initial`, `scene_change`, `novel_region`, `stage_done`,
       `escalation`). Uses perceptual signature similarity so duplicate error/stuck frames
       overwrite their own redundant neighbor rather than evicting unique map regions.
    2. **Meeting Rail & True Sawtooth Reset**:
       Advances `active_segment_start_event_idx` and appends a compact segment summary when a
       stage settles, allowing `SashContextTransform` to slice out old stage body turns cleanly
       without mutating historical turns every step.
    3. **Perceptual Anti-Loop Guardrail**:
       Compares 16x16 quantized grayscale MAD (< 4.2 = visually stagnant despite countdown ticks
       or torch flicker) across consecutive turns, plus repeated objective stagnation tracking.
    """

    STATE_KEY = "sash_working_state"

    def __init__(
        self,
        *,
        max_upper_milestones: int = 6,
        max_lower_frames: int = 4,
        stagnation_mad_threshold: float = 4.2,
        novel_region_mad_threshold: float = 18.0,
    ) -> None:
        self.max_upper_milestones = max_upper_milestones
        self.max_lower_frames = max_lower_frames
        self.stagnation_mad_threshold = stagnation_mad_threshold
        self.novel_region_mad_threshold = novel_region_mad_threshold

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

    def is_novel_view(self, session_state: dict[str, Any], frame_or_bytes: np.ndarray | bytes | None) -> bool:
        """Return True if `frame_or_bytes` differs meaningfully from all existing Upper Sash milestones."""
        if frame_or_bytes is None:
            return False
        ws = self.get_state(session_state)
        if not ws.milestones:
            return True
        sig = compute_perceptual_signature(frame_or_bytes)
        min_mad = min(
            (signature_mad(sig, m.sig) for m in ws.milestones if m.sig),
            default=255.0,
        )
        return min_mad >= self.novel_region_mad_threshold

    def promote_milestone(
        self,
        session_state: dict[str, Any],
        *,
        stage: str,
        scene: str,
        trigger: Literal[
            "initial",
            "scene_change",
            "stage_done",
            "escalation",
            "novel_region",
            "transient_peak",
            "plan_update",
        ],
        summary: str,
        screenshot_ref: str,
        current_event_count: int,
        sawtooth_reset: bool = True,
        frame_or_bytes: np.ndarray | bytes | None = None,
    ) -> VisualMilestone:
        ws = self.get_state(session_state)
        ws.current_scene = scene or ws.current_scene
        sig = compute_perceptual_signature(frame_or_bytes) if frame_or_bytes is not None else []
        next_id = (ws.milestones[-1].milestone_id + 1) if ws.milestones else 1

        ms = VisualMilestone(
            milestone_id=next_id,
            stage=stage,
            scene=ws.current_scene,
            trigger=trigger,
            summary=summary,
            screenshot_ref=screenshot_ref,
            sig=sig,
            created_event_idx=current_event_count,
        )

        # Deduplicate consecutive visually-identical escalation/stage milestones in place
        if (
            sig
            and len(ws.milestones) >= 2
            and trigger in ("escalation", "stage_done")
            and ws.milestones[-1].trigger == trigger
            and ws.milestones[-1].sig
            and signature_mad(sig, ws.milestones[-1].sig) < 8.5
        ):
            ws.milestones[-1] = ms
        else:
            ws.milestones.append(ms)

        # Diversity-preserving eviction when over capacity:
        # Always preserve milestone #1 (`initial`) and newest milestone; evict the most visually
        # redundant middle milestone (minimum MAD to its closest remaining neighbor), favoring
        # dropping duplicate `escalation`s before `scene_change`/`novel_region` map anchors.
        while len(ws.milestones) > self.max_upper_milestones:
            start_idx = 1 if (self.max_upper_milestones >= 2 and ws.milestones[0].trigger == "initial") else 0
            end_idx = len(ws.milestones) - 1  # protect newest just promoted
            if end_idx <= start_idx:
                ws.milestones.pop(0)
                continue

            best_evict_idx = start_idx
            best_score = float("inf")
            for idx in range(start_idx, end_idx):
                cand = ws.milestones[idx]
                if cand.sig:
                    nearest = min(
                        (
                            signature_mad(cand.sig, other.sig)
                            for j, other in enumerate(ws.milestones)
                            if j != idx and other.sig
                        ),
                        default=50.0,
                    )
                else:
                    nearest = 20.0
                # Slightly lower retention score for escalations so unique map regions survive longer
                priority_bonus = (
                    18.0
                    if cand.trigger in ("scene_change", "novel_region", "transient_peak")
                    else (0.0 if cand.trigger == "escalation" else 8.0)
                )
                age_bonus = (idx - start_idx) * 1.5
                score = nearest + priority_bonus + age_bonus
                if score < best_score:
                    best_score = score
                    best_evict_idx = idx
            ws.milestones.pop(best_evict_idx)

        if sawtooth_reset:
            # Only advance the sawtooth boundary on clean scene transitions or completed stages,
            # preserving current-stage failure clues when an escalation occurs.
            ws.active_segment_start_event_idx = current_event_count
            ws.stage_summaries.append(f"[{ws.current_scene}] {stage}: {summary[:110]}")
            if len(ws.stage_summaries) > 12:
                del ws.stage_summaries[:-12]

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
        frame_bytes: np.ndarray | bytes | None = None,
    ) -> str:
        """
        Detect repeated identical actions or visually stagnant screens using perceptual 16x16 MAD
        (robust to countdown timers, torch flicker, and idle NPC motion).
        """
        ws = self.get_state(session_state)
        sig = compute_perceptual_signature(frame_bytes) if frame_bytes is not None else []

        same_action = bool(
            ws.recent_action_signatures and ws.recent_action_signatures[-1] == action_signature
        )
        mad_prev = (
            signature_mad(sig, ws.recent_frame_sigs[-1])
            if (sig and ws.recent_frame_sigs)
            else 255.0
        )
        visually_stagnant = bool(sig and ws.recent_frame_sigs and mad_prev < self.stagnation_mad_threshold)

        # Also catch alternating/stalled loops where screen stays in the exact same area for >= 3 turns
        area_stalled = False
        if sig and len(ws.recent_frame_sigs) >= 2:
            mad_2ago = signature_mad(sig, ws.recent_frame_sigs[-2])
            if mad_prev < (self.stagnation_mad_threshold + 1.5) and mad_2ago < (self.stagnation_mad_threshold + 1.5):
                area_stalled = True

        if (same_action and visually_stagnant) or (visually_stagnant and action_signature != "observe_screen") or area_stalled:
            ws.consecutive_no_change += 1
        else:
            ws.consecutive_no_change = 0
            ws.guardrail_warning = ""

        ws.recent_action_signatures.append(action_signature)
        if len(ws.recent_action_signatures) > 8:
            del ws.recent_action_signatures[:-8]
        if sig:
            ws.recent_frame_sigs.append(sig)
            if len(ws.recent_frame_sigs) > 8:
                del ws.recent_frame_sigs[:-8]

        if ws.consecutive_no_change >= 2:
            ws.guardrail_warning = (
                f"Detected {ws.consecutive_no_change} consecutive visually stagnant turns (MAD={mad_prev:.1f}) "
                f"after `{action_signature}`. Change strategy: inspect any transient peak frames, check "
                "Upper Sash map anchors, or try a different location/tool."
            )
        return ws.guardrail_warning


class SashContextTransform:
    """
    Cache-preserving SASH ContextTransform (immutable prefix -> append-only stage -> dynamic tail):

      1. **Static Prefix** (`role="system"`): system instructions + static rules ONLY -> 100% cache hit.
      2. **Upper Sash** (`role="user"`, `cache_control="ephemeral"`): preserved visual decision milestones
         (stable inside a stage, expands monotonically only at Meeting Rail boundaries).
      3. **Lower Sash Body**: strictly sliced from `active_segment_start_event_idx` onward (true
         sawtooth reset at Meeting Rails!), keeping turns append-only inside a stage without mutating
         earlier turns every step. Only falls back to folding images if a single stage exceeds `max_lower_frames`.
      4. **Dynamic WorkingState & Scene Topology Tail** (`role="user"` at the VERY END): placed AFTER
         all cached history so per-step checklist/note/scene updates NEVER invalidate prefix caching!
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

        # 1. Keep ONLY truly immutable leading system instructions in `prefix`
        #    (drop per-step sliding compaction summaries if any leaked in, since SASH owns segment folding)
        prefix: list[Message] = []
        body: list[Message] = []
        in_prefix = True
        for m in messages:
            if in_prefix and m.role == "system":
                txt = m.text
                if txt.startswith("[Compacted segment:") or txt.startswith("[Working State]"):
                    continue
                prefix.append(m)
            else:
                in_prefix = False
                if m.role == "system" and (
                    m.text.startswith("[Compacted segment:") or m.text.startswith("[Working State]")
                ):
                    continue
                body.append(m)

        # 2. Apply true Sawtooth segment slice using `active_segment_start_event_idx`
        #    Keep the initial user task message (body[0]) plus events from active_segment_start_event_idx onward,
        #    ensuring we never start with an orphaned `tool` result (advance past leading tool messages).
        if ws.active_segment_start_event_idx > 0 and session.events:
            seg_events = [
                e for e in session.events if e.index >= ws.active_segment_start_event_idx
            ]
            while seg_events and seg_events[0].kind == "tool_result":
                seg_events.pop(0)
            if seg_events:
                head_user = [body[0]] if (body and body[0].role == "user") else []
                sliced = [e.message.model_copy(deep=True) for e in seg_events]
                # Avoid duplicating body[0] if active_segment_start_event_idx still includes event 0
                if head_user and seg_events[0].index == 0:
                    body = sliced
                else:
                    body = head_user + sliced

        # 2b. Backfill semantic S2 observation onto any milestone whose screenshot S2 has since read
        #     and summarized in a subsequent assistant turn (runs once per milestone, then freezes).
        if ws.milestones and session.events:
            for ms in ws.milestones:
                if ms.s2_observation:
                    continue
                for ev in session.events:
                    if ev.index > ms.created_event_idx and ev.kind == "assistant":
                        obs = " ".join((ev.message.text or "").split())
                        if obs:
                            ms.s2_observation = obs[:180]
                        break

        # 3. Upper Sash visual milestones (stable within a stage -> placed right after static prefix)
        upper_messages: list[Message] = []
        if ws.milestones:
            parts: list[ContentPart] = [
                ContentPart.from_text(
                    "[SASH Upper Sash · Visual Decision Milestones]\n"
                    "Preserved visual anchors across regions, transitions, and transient cues:"
                )
            ]
            for ms in ws.milestones:
                obs_clause = f" | S2 Observed: {ms.s2_observation}" if ms.s2_observation else ""
                parts.append(
                    ContentPart.from_text(
                        f"- Milestone #{ms.milestone_id} [{ms.trigger} | scene={ms.scene} | stage={ms.stage}]: "
                        f"{ms.summary}{obs_clause}"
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

        # 4. Lower Sash Body: strictly append-only inside a stage; fold only if a single stage grows huge
        lower_image_positions: list[tuple[int, int]] = []
        for mi, m in enumerate(body):
            for pi, p in enumerate(m.parts):
                if p.type in ("image_ref", "image_base64"):
                    lower_image_positions.append((mi, pi))

        keep_lower = (
            set(lower_image_positions[-self.sash_manager.max_lower_frames :])
            if self.sash_manager.max_lower_frames > 0
            else set()
        )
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
                elif (
                    p.type == "text"
                    and p.text is not None
                    and cloned.role == "tool"
                    and len(p.text) > self.max_tool_text_chars
                ):
                    new_parts.append(
                        ContentPart.from_text(p.text[: self.max_tool_text_chars] + "\n...[truncated]")
                    )
                else:
                    new_parts.append(p)
            cloned.parts = new_parts
            cleaned_body.append(cloned)

        # 5. Dynamic Working State + Scene Topology placed at the VERY TAIL (as user note, NOT system!)
        #    This prevents per-step WorkingState changes from invalidating Anthropic/Gemini prefix cache.
        dynamic_blocks = [ws.render_compact_text()]
        if self.topology_lookup is not None:
            scene_kb = self.topology_lookup(ws.current_scene, session.task)
            if scene_kb:
                dynamic_blocks.append(scene_kb)
        working_tail_msg = Message.user("\n\n".join(dynamic_blocks))
        working_tail_msg.metadata["sash"] = "working_tail"

        session.state["_last_context_snapshot"] = {
            "scene": ws.current_scene,
            "active_segment_start_event_idx": ws.active_segment_start_event_idx,
            "plan": [
                {"id": p.id, "title": p.title, "status": p.status, "notes": p.notes}
                for p in ws.plan
            ],
            "milestones": [
                {
                    "milestone_id": m.milestone_id,
                    "trigger": m.trigger,
                    "scene": m.scene,
                    "stage": m.stage,
                    "summary": m.summary,
                    "s2_observation": m.s2_observation,
                    "screenshot_ref": m.screenshot_ref,
                }
                for m in ws.milestones
            ],
            "lower_kept_refs": [
                cleaned_body[mi].parts[pi].image_ref
                for mi, pi in sorted(keep_lower)
                if cleaned_body[mi].parts[pi].image_ref
            ],
            "guardrail_warning": ws.guardrail_warning,
        }

        return prefix + upper_messages + cleaned_body + [working_tail_msg]
