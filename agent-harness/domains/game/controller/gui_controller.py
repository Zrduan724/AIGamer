from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import SubLoopExecutor, SubLoopStepOutcome
from domains.game.controller.jev_client import JevBox, JevDecisionClient, JevGuiDecision
from domains.game.env.scrcpy_driver import ScrcpyClient


@dataclass
class GuiGoal:
    """Bounded discrete GUI interaction specification handed from System Two to GuiController."""

    objective: str
    target_description: str
    completion_criteria: str
    hint: str = ""
    allowed_actions: list[str] = field(
        default_factory=lambda: [
            "click_target",
            "dismiss_popup",
            "scroll_down",
            "scroll_up",
            "wait",
            "done",
            "escalate",
        ]
    )
    scroll_region_norm: tuple[float, float, float, float] = (0.12, 0.25, 0.55, 0.72)
    resize_width: int = 480
    jpeg_quality: int = 80
    settle_delay_s: float = 0.65
    done_prob_threshold: float = 0.80
    min_box_confidence: float = 0.30
    popup_examples_hint: str = "reward overlays, confirmation dialogs, notices, or story dialogues"
    popup_close_hint: str = (
        "the primary claim/confirm/close button (such as 'Confirm', 'Claim', 'OK', 'X', or tap-to-continue area)"
    )
    # Optional click-once mode when visual completion is hard to distinguish (e.g. tap-to-continue)
    complete_after_single_tap: bool = False


@dataclass
class GuiStepTelemetry:
    step: int
    decide_ms: int
    action: str
    confidence: float
    goal_completed_prob: float
    target_visible_prob: float
    popup_blocking_prob: float
    tap_px: tuple[int, int] | None
    box_conf: float | None
    status: str
    reason: str


def encode_frame_jpeg(bgr: np.ndarray, *, resize_width: int = 480, jpeg_quality: int = 80) -> bytes:
    """Fast JPEG encoder preserving aspect ratio for low-latency GUI grounding."""
    h, w = bgr.shape[:2]
    if resize_width > 0 and w != resize_width:
        scale = resize_width / float(w)
        img = cv2.resize(bgr, (resize_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        img = bgr
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        raise RuntimeError("Failed to encode GUI frame to JPEG.")
    return enc.tobytes()


class GuiController(SubLoopExecutor):
    """
    Discrete Touch GUI Controller (System One peer to NavigationController).

    Handles menus, scrollable shortcut panels, modal popups ('离线收入', '恭喜获得'),
    and scene transitions ('回城', '进入诊所') using a single parallel Jev System One
    fan-out call per step (Choice + Noul + Box), executing taps/swipes via ScrcpyClient.
    """

    name = "gui_controller"

    def __init__(
        self,
        *,
        scrcpy_client: ScrcpyClient,
        jev_client: JevDecisionClient,
        gui_goal: GuiGoal,
    ) -> None:
        self.scrcpy_client = scrcpy_client
        self.jev_client = jev_client
        self.gui_goal = gui_goal
        self._recent_actions: list[str] = []
        self._tapped_once: bool = False
        self.telemetry: list[GuiStepTelemetry] = []

    def _box_to_tap_px(self, box: JevBox) -> tuple[int, int]:
        cx, cy = box.center
        w = max(1, self.scrcpy_client.screen_width)
        h = max(1, self.scrcpy_client.screen_height)
        x = max(2, min(w - 3, int(round(cx * w))))
        y = max(2, min(h - 3, int(round(cy * h))))
        return x, y

    @staticmethod
    def _is_dark_loading_screen(bgr: np.ndarray) -> bool:
        """Detect black/logo transition loading screens (e.g. 'LAST ASYLUM' between town and clinic)."""
        h, w = bgr.shape[:2]
        # Check outer 80% perimeter bands (logo sits in center while background is pure black)
        top = bgr[: int(h * 0.25), :]
        bot = bgr[int(h * 0.75) :, :]
        perimeter_luma = float(0.5 * (top.mean() + bot.mean()))
        overall_luma = float(bgr.mean())
        return perimeter_luma < 14.0 and overall_luma < 26.0

    async def _wait_out_loading_screen(self, *, max_wait_s: float = 4.5) -> int:
        """
        After tapping a scene-transition button, wait locally if a dark loading screen appears
        so System Two receives the loaded destination frame directly without wasting an LLM wait turn.
        """
        t0 = time.monotonic()
        deadline = t0 + max_wait_s
        saw_loading = False
        while time.monotonic() < deadline:
            frame = self.scrcpy_client.get_latest_frame(copy=False)
            if frame is None:
                await asyncio.sleep(0.15)
                continue
            if self._is_dark_loading_screen(frame.bgr):
                saw_loading = True
                await asyncio.sleep(0.25)
                continue
            if saw_loading:
                # Brief extra settle once the destination frame finishes fading in
                await asyncio.sleep(0.35)
                break
            break
        return int((time.monotonic() - t0) * 1000) if saw_loading else 0

    async def _scroll(self, direction: str) -> str:
        x1n, y1n, x2n, y2n = self.gui_goal.scroll_region_norm
        w = max(1, self.scrcpy_client.screen_width)
        h = max(1, self.scrcpy_client.screen_height)
        mx = int(round(0.5 * (x1n + x2n) * w))
        top_y = int(round(y1n * h))
        bot_y = int(round(y2n * h))
        if direction == "scroll_down":
            # Finger drags upward to scroll list content down
            await asyncio.to_thread(self.scrcpy_client.swipe, mx, bot_y, mx, top_y, duration_ms=340, steps=12)
            return f"scroll_down({mx},{bot_y}->{mx},{top_y})"
        await asyncio.to_thread(self.scrcpy_client.swipe, mx, top_y, mx, bot_y, duration_ms=340, steps=12)
        return f"scroll_up({mx},{top_y}->{mx},{bot_y})"

    def _record(
        self,
        step: int,
        dec: JevGuiDecision,
        tap_px: tuple[int, int] | None,
        box_conf: float | None,
        status: str,
        reason: str,
    ) -> None:
        self.telemetry.append(
            GuiStepTelemetry(
                step=step,
                decide_ms=dec.decide_ms,
                action=dec.action,
                confidence=dec.action_confidence,
                goal_completed_prob=dec.goal_completed_prob,
                target_visible_prob=dec.target_visible_prob,
                popup_blocking_prob=dec.popup_blocking_prob,
                tap_px=tap_px,
                box_conf=box_conf,
                status=status,
                reason=reason,
            )
        )

    async def step(
        self,
        step_index: int,
        *,
        tracer: EventTracer,
        parent_span_id: str,
        cancel: CancellationToken,
    ) -> SubLoopStepOutcome:
        cancel.raise_if_cancelled()

        frame = self.scrcpy_client.get_latest_frame(copy=True)
        if frame is None:
            await asyncio.sleep(0.08)
            return SubLoopStepOutcome(status="continue", action="wait_frame", summary="Waiting for scrcpy frame")

        t0 = time.monotonic()
        jpg = encode_frame_jpeg(
            frame.bgr,
            resize_width=self.gui_goal.resize_width,
            jpeg_quality=self.gui_goal.jpeg_quality,
        )
        prep_ms = max(1, int((time.monotonic() - t0) * 1000))

        dec = await self.jev_client.decide_gui(
            image_bytes=jpg,
            image_format="jpg",
            objective=self.gui_goal.objective,
            target_description=self.gui_goal.target_description,
            completion_criteria=self.gui_goal.completion_criteria,
            allowed_actions=self.gui_goal.allowed_actions,
            recent_actions=self._recent_actions,
            hint=self.gui_goal.hint,
            popup_examples_hint=self.gui_goal.popup_examples_hint,
            popup_close_hint=self.gui_goal.popup_close_hint,
        )

        # 1. Completion check (either high Noul probability or Choice == done when not blocked by popup)
        if (
            dec.goal_completed_prob >= self.gui_goal.done_prob_threshold
            or (
                dec.action == "done"
                and dec.popup_blocking_prob < 0.45
                and (dec.goal_completed_prob >= 0.35 or dec.action_confidence >= 0.35)
            )
        ):
            reason = f"gui_goal_completed(done_prob={dec.goal_completed_prob:.2f}, action={dec.action})"
            self._record(step_index, dec, None, None, "done", reason)
            return SubLoopStepOutcome(
                status="done",
                action="done",
                reason=reason,
                timings_ms={"prep_ms": prep_ms, "decide_ms": dec.decide_ms},
                summary=f"Step {step_index}: GUI goal completed ({reason})",
            )

        action = dec.action

        # 2. Dismiss modal popup if blocking and requested (or high popup probability with non-click choice)
        if action == "dismiss_popup" or (
            dec.popup_blocking_prob >= 0.80 and action not in ("click_target", "done")
        ):
            box = dec.popup_close_box
            if box is not None and box.confidence >= self.gui_goal.min_box_confidence:
                tx, ty = self._box_to_tap_px(box)
                bconf = box.confidence
            else:
                # Safe fallback: tap lower-middle empty area ('点击屏幕继续')
                tx = int(self.scrcpy_client.screen_width * 0.50)
                ty = int(self.scrcpy_client.screen_height * 0.86)
                bconf = 0.0
            await asyncio.to_thread(self.scrcpy_client.tap, tx, ty)
            self._recent_actions.append(f"dismiss_popup({tx},{ty})")
            await asyncio.sleep(self.gui_goal.settle_delay_s)
            self._record(step_index, dec, (tx, ty), bconf, "continue", f"tapped_popup_close({tx},{ty})")
            return SubLoopStepOutcome(
                status="continue",
                action=f"dismiss_popup({tx},{ty})",
                reason=f"popup_prob={dec.popup_blocking_prob:.2f}",
                timings_ms={"prep_ms": prep_ms, "decide_ms": dec.decide_ms},
                summary=f"Step {step_index}: dismissed popup at ({tx},{ty})",
            )

        # 3. Click grounded target box
        if action == "click_target":
            box = dec.target_box
            if box is None or box.confidence < self.gui_goal.min_box_confidence:
                # If target isn't confidently boxed yet, scroll if allowed or wait once
                if "scroll_down" in self.gui_goal.allowed_actions and dec.target_visible_prob < 0.50:
                    detail = await self._scroll("scroll_down")
                    self._recent_actions.append(detail)
                    await asyncio.sleep(self.gui_goal.settle_delay_s)
                    self._record(step_index, dec, None, box.confidence if box else 0.0, "continue", "low_box_conf_scroll_down")
                    return SubLoopStepOutcome(
                        status="continue",
                        action=detail,
                        reason="target box low confidence; scrolled down",
                        timings_ms={"prep_ms": prep_ms, "decide_ms": dec.decide_ms},
                    )
                reason = f"target_box_unavailable(vis={dec.target_visible_prob:.2f}, box_conf={box.confidence if box else 0.0:.2f})"
                self._record(step_index, dec, None, box.confidence if box else 0.0, "escalate", reason)
                return SubLoopStepOutcome(
                    status="escalate",
                    action="escalate",
                    reason=reason,
                    timings_ms={"prep_ms": prep_ms, "decide_ms": dec.decide_ms},
                )

            tx, ty = self._box_to_tap_px(box)
            await asyncio.to_thread(self.scrcpy_client.tap, tx, ty)
            self._recent_actions.append(f"click_target({tx},{ty})")
            await asyncio.sleep(self.gui_goal.settle_delay_s)
            loading_ms = await self._wait_out_loading_screen()

            if self.gui_goal.complete_after_single_tap:
                self._tapped_once = True
                reason = f"single_tap_completed({tx},{ty},conf={box.confidence:.2f},loading_ms={loading_ms})"
                self._record(step_index, dec, (tx, ty), box.confidence, "done", reason)
                return SubLoopStepOutcome(
                    status="done",
                    action=f"click_target({tx},{ty})",
                    reason=reason,
                    timings_ms={"prep_ms": prep_ms, "decide_ms": dec.decide_ms, "loading_ms": loading_ms},
                    summary=f"Step {step_index}: tapped target at ({tx},{ty}) and completed",
                )

            self._record(step_index, dec, (tx, ty), box.confidence, "continue", f"tapped_target({tx},{ty},loading_ms={loading_ms})")
            return SubLoopStepOutcome(
                status="continue",
                action=f"click_target({tx},{ty})",
                reason=f"box_conf={box.confidence:.2f}, loading_ms={loading_ms}",
                timings_ms={"prep_ms": prep_ms, "decide_ms": dec.decide_ms, "loading_ms": loading_ms},
                summary=f"Step {step_index}: tapped target at ({tx},{ty}) (conf={box.confidence:.2f})",
            )

        # 4. Scroll list / panel
        if action in ("scroll_down", "scroll_up"):
            detail = await self._scroll(action)
            self._recent_actions.append(detail)
            await asyncio.sleep(self.gui_goal.settle_delay_s)
            self._record(step_index, dec, None, None, "continue", detail)
            return SubLoopStepOutcome(
                status="continue",
                action=detail,
                reason=f"choice={action}",
                timings_ms={"prep_ms": prep_ms, "decide_ms": dec.decide_ms},
                summary=f"Step {step_index}: {detail}",
            )

        # 5. Wait for transition/animation
        if action == "wait":
            await asyncio.sleep(self.gui_goal.settle_delay_s)
            self._recent_actions.append("wait")
            self._record(step_index, dec, None, None, "continue", "wait_transition")
            return SubLoopStepOutcome(
                status="continue",
                action="wait",
                reason="transition_or_animation",
                timings_ms={"prep_ms": prep_ms, "decide_ms": dec.decide_ms},
            )

        # 6. Escalate
        reason = f"jev_gui_escalate(action={action}, conf={dec.action_confidence:.2f})"
        self._record(step_index, dec, None, None, "escalate", reason)
        return SubLoopStepOutcome(
            status="escalate",
            action="escalate",
            reason=reason,
            timings_ms={"prep_ms": prep_ms, "decide_ms": dec.decide_ms},
            summary=f"Step {step_index}: GUI controller escalated ({reason})",
        )
