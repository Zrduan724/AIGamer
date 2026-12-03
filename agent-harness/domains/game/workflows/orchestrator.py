from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any, Literal

from core.budget import Budget, CancellationToken
from core.events import EventTracer, new_id
from domains.game.controller.gui_controller import encode_frame_jpeg
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.env.scrcpy_driver import ScrcpyClient
from domains.game.tools.controller_tools import (
    build_gui_controller_tool,
    build_navigation_controller_tool,
)
from models.base import ToolCallRequest
from tools.registry import ToolRegistry
from tools.runtime import ToolRuntime
from tools.schema import ToolResult


@dataclass
class TaskStage:
    """Declarative stage in a System Two multi-controller workflow."""

    name: str
    controller: Literal["gui", "nav"]
    args: dict[str, Any]
    optional: bool = False
    max_popup_recoveries: int = 2
    # Optional custom popup dismissal args if a modal interrupts this stage
    popup_dismiss_args: dict[str, Any] = field(
        default_factory=lambda: {
            "objective": "Dismiss or claim the active reward/notice popup so gameplay resumes",
            "target_description": "the claim/confirm button ('领取', '确定') or lower blank area ('点击屏幕继续') of the popup",
            "completion_criteria": "No modal popup, dimmed reward overlay ('恭喜获得', '离线收入'), or notice dialog is covering the game screen",
            "allowed_actions": ["dismiss_popup", "click_target", "wait", "done", "escalate"],
            "max_steps": 4,
            "timeout_seconds": 12.0,
        }
    )


@dataclass
class StageOutcome:
    stage_name: str
    controller: str
    ok: bool
    status: str
    steps: int
    duration_ms: int
    recoveries: int
    reason: str


@dataclass
class TaskExecutionReport:
    task_name: str
    ok: bool
    duration_ms: int
    stages: list[StageOutcome] = field(default_factory=list)
    events_count: int = 0


class GameTaskOrchestrator:
    """
    Lightweight System Two Task Orchestrator.

    Executes declarative multi-stage mobile game workflows exclusively through ToolRuntime
    using the two peer System One controllers:
      - `run_gui_controller` (discrete taps, list scrolling, scene switching, popup dismissal)
      - `run_navigation_controller` (continuous 25 Hz virtual-joystick movement)

    Key architectural property:
    - When `run_navigation_controller` escalates due to an async modal popup interrupt
      (`interrupted_by_popup` or `jev_popup_blocking`), System Two automatically invokes
      `run_gui_controller` to claim/dismiss the popup and seamlessly resumes navigation.
    - All spans, subloop steps, recoveries, and latencies flow into one unified EventTracer.
    """

    def __init__(
        self,
        *,
        scrcpy_client: ScrcpyClient,
        jev_client: JevDecisionClient,
        tracer: EventTracer | None = None,
    ) -> None:
        self.scrcpy_client = scrcpy_client
        self.jev_client = jev_client
        self.tracer = tracer or EventTracer()

        self.registry = ToolRegistry()
        self.registry.register(
            build_gui_controller_tool(scrcpy_client=scrcpy_client, jev_client=jev_client)
        )
        self.registry.register(
            build_navigation_controller_tool(scrcpy_client=scrcpy_client, jev_client=jev_client)
        )
        self.runtime = ToolRuntime(self.registry, self.tracer)

    async def probe_scene(self, questions: dict[str, str]) -> tuple[dict[str, float], int]:
        """Single-call Jev Noul screen state probe for System Two routing decisions."""
        frame = self.scrcpy_client.get_latest_frame(copy=True)
        if frame is None:
            raise RuntimeError("No scrcpy frame available for scene probe.")
        jpg = encode_frame_jpeg(frame.bgr, resize_width=480, jpeg_quality=80)
        return await self.jev_client.check_state(image_bytes=jpg, questions=questions)

    @staticmethod
    def _is_popup_escalation(res: ToolResult) -> bool:
        msg = (res.error_message or "") + " " + (res.output or "")
        return any(k in msg for k in ("interrupted_by_popup", "jev_popup_blocking", "popup"))

    async def run_stages(
        self,
        task_name: str,
        stages: list[TaskStage],
        *,
        timeout_seconds: float = 120.0,
        on_stage_done: Any | None = None,
    ) -> TaskExecutionReport:
        t0 = time.monotonic()
        cancel = CancellationToken()
        budget = Budget(max_steps=80, max_wall_seconds=timeout_seconds)
        session_state: dict[str, Any] = {}
        outcomes: list[StageOutcome] = []
        all_ok = True

        with self.tracer.span("task.orchestrator", task_name=task_name) as root_span:
            for stage in stages:
                tool_name = (
                    "run_gui_controller" if stage.controller == "gui" else "run_navigation_controller"
                )
                recoveries = 0
                st_t0 = time.monotonic()
                total_steps = 0
                last_res: ToolResult | None = None

                with self.tracer.span(
                    f"stage.{stage.name}",
                    parent_span_id=root_span.id,
                    controller=stage.controller,
                ) as stage_span:
                    while True:
                        res = await self.runtime.execute(
                            ToolCallRequest(
                                id=new_id("tc"),
                                name=tool_name,
                                arguments=stage.args,
                            ),
                            parent_span_id=stage_span.id,
                            cancel=cancel,
                            budget=budget,
                            session_state=session_state,
                        )
                        last_res = res
                        total_steps += int((res.data or {}).get("steps", 0))

                        if res.ok:
                            break

                        # Seamless System Two popup recovery when NavigationController is interrupted
                        if (
                            stage.controller == "nav"
                            and self._is_popup_escalation(res)
                            and recoveries < stage.max_popup_recoveries
                        ):
                            recoveries += 1
                            self.tracer.emit(
                                "orchestrator.popup_recovery",
                                parent_span_id=stage_span.id,
                                stage=stage.name,
                                attempt=recoveries,
                                trigger=res.error_message,
                            )
                            rec_res = await self.runtime.execute(
                                ToolCallRequest(
                                    id=new_id("tc"),
                                    name="run_gui_controller",
                                    arguments=stage.popup_dismiss_args,
                                ),
                                parent_span_id=stage_span.id,
                                cancel=cancel,
                                budget=budget,
                                session_state=session_state,
                            )
                            total_steps += int((rec_res.data or {}).get("steps", 0))
                            if rec_res.ok:
                                await asyncio.sleep(0.35)
                                continue
                        break

                assert last_res is not None
                st_ms = int((time.monotonic() - st_t0) * 1000)
                st_status = str((last_res.data or {}).get("status", "success" if last_res.ok else "failed"))
                st_reason = str((last_res.data or {}).get("reason", last_res.error_message or "ok"))
                outcome = StageOutcome(
                    stage_name=stage.name,
                    controller=stage.controller,
                    ok=last_res.ok,
                    status=st_status,
                    steps=total_steps,
                    duration_ms=st_ms,
                    recoveries=recoveries,
                    reason=st_reason,
                )
                outcomes.append(outcome)
                if on_stage_done is not None:
                    on_stage_done(outcome)

                if not last_res.ok and not stage.optional:
                    all_ok = False
                    break

        return TaskExecutionReport(
            task_name=task_name,
            ok=all_ok,
            duration_ms=int((time.monotonic() - t0) * 1000),
            stages=outcomes,
            events_count=len(self.tracer.events),
        )


def build_clinic_roundtrip_stages(*, collect_steps: int = 8) -> list[TaskStage]:
    """
    Declarative end-to-end workflow for the clinic gameplay loop:
      1. Dismiss any blocking popup / offline income modal if present (optional)
      2. Navigate inside clinic to collect floor copper coins / glowing chest (with auto popup recovery)
      3. Tap bottom-right '回城' button to return to the town overworld map
      4. Re-enter clinic from the town overworld (or open left shortcut panel -> 诊所)
    """
    return [
        TaskStage(
            name="dismiss_initial_modal",
            controller="gui",
            optional=True,
            args={
                "objective": "Dismiss any active offline income ('离线收入') or reward popup ('恭喜获得') if present",
                "target_description": "the yellow '领取' claim button, '确定' button, or popup close area",
                "completion_criteria": "Normal clinic or town gameplay is visible with no blocking modal popup",
                "allowed_actions": ["dismiss_popup", "click_target", "done", "wait"],
                "max_steps": 3,
                "timeout_seconds": 10.0,
            },
        ),
        TaskStage(
            name="clinic_collect_coins",
            controller="nav",
            optional=True,
            args={
                "goal": "Walk to the nearest pile of stacked brown copper coins on the clinic floor to collect them",
                "target_description": "a pile of stacked brown copper coins lying on the clinic floor",
                "offscreen_hint": "Move along the open gray stone corridor to find stacked brown coins",
                "max_steps": collect_steps,
                "timeout_seconds": 12.0,
                "arrival_distance_norm": 0.08,
                "reached_prob_threshold": 0.80,
            },
        ),
        TaskStage(
            name="return_to_town",
            controller="gui",
            args={
                "objective": "Tap the bottom-right '回城' (Return to Town) house icon to leave the clinic and go back to the outdoor town map",
                "target_description": "the house icon labeled '回城' at the bottom-right corner of the screen",
                "completion_criteria": "The outdoor overworld town map with buildings/trees and bottom-right button labeled '世界' (or no indoor clinic floor) is visible",
                "allowed_actions": ["click_target", "dismiss_popup", "wait", "done", "escalate"],
                "max_steps": 5,
                "timeout_seconds": 15.0,
            },
        ),
    ]
