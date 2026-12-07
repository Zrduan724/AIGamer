from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import numpy as np

from core.budget import Budget, CancellationToken, TokenUsage
from core.config import ContextConfig
from core.context import ContextEngine
from core.events import EventTracer
from core.loop import run_agent
from core.session import Session
from domains.game.controller.jev_client import JevBox, JevTacticalOutput
from domains.game.domain import create_live_autonomous_game_domain
from domains.game.env.scrcpy_driver import ScrcpyFrame
from domains.game.memory.sash_memory import SashContextTransform, SashMemoryManager
from domains.game.memory.topology_memory import EpisodicPlaybookMemory, SemanticTopologyMemory
from models.base import Message, ModelAdapter, ModelResponse, ToolCallRequest
from storage.blob_store import BlobStore
from storage.session_store import SessionStore
from tools.permissions import PermissionPolicy
from tools.registry import ToolRegistry
from tools.runtime import ToolRuntime


class _FakeScrcpy:
    def __init__(self) -> None:
        self.screen_width = 496
        self.screen_height = 1080
        self.taps: list[tuple[int, int]] = []
        self.swipes: list[tuple[int, int, int, int]] = []
        self.touches: list[tuple[int, int, int]] = []
        self._frame_val = 60

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
        self._frame_val = (self._frame_val + 17) % 200 + 30
        bgr = np.full((1080, 496, 3), self._frame_val, dtype=np.uint8)
        return ScrcpyFrame(bgr=bgr, width=496, height=1080, timestamp=0.0, frame_index=1)

    def tap(self, x: int, y: int, **_: Any) -> None:
        self.taps.append((x, y))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **_: Any) -> None:
        self.swipes.append((x1, y1, x2, y2))

    def inject_touch(self, action: int, x: int, y: int, **_: Any) -> None:
        self.touches.append((action, x, y))


class _FakeJev:
    def __init__(self) -> None:
        self.scene_seq = [
            {"town_overworld": 0.96, "clinic_indoor": 0.04, "modal_popup": 0.05},  # observe
            {"town_overworld": 0.05, "clinic_indoor": 0.94, "modal_popup": 0.05},  # after enter clinic
            {"town_overworld": 0.04, "clinic_indoor": 0.95, "modal_popup": 0.05},  # after collect coins
            {"town_overworld": 0.95, "clinic_indoor": 0.05, "modal_popup": 0.05},  # after return town
        ]
        self.scene_idx = 0

    async def check_state(self, **_: Any) -> tuple[dict[str, float], int]:
        idx = min(self.scene_idx, len(self.scene_seq) - 1)
        self.scene_idx += 1
        return self.scene_seq[idx], 120

    async def check_popup(self, **_: Any) -> dict[str, Any]:
        return {"blocking_prob": 0.02, "close_box": None, "decide_ms": 80}

    async def locate_box(self, **_: Any) -> dict[str, Any]:
        return {
            "visible_prob": 0.1,
            "risky_prob": 0.0,
            "target_box": JevBox(left=0.46, top=0.45, right=0.54, bottom=0.53, confidence=0.88),
            "decide_ms": 80,
        }

    async def check_condition(self, **_: Any) -> dict[str, Any]:
        return {"prob": 0.94, "decide_ms": 80}

    async def pick_open_direction(self, **_: Any) -> dict[str, Any]:
        return {"direction": "move_S", "confidence": 0.85, "probabilities": {"move_S": 0.85}, "decide_ms": 80}

    async def decide_tactical(self, **_: Any) -> JevTacticalOutput:
        return JevTacticalOutput(
            action="done",
            action_confidence=0.95,
            goal_completed_prob=0.94,
            target_visible_prob=0.1,
            popup_blocking_prob=0.02,
            target_box=JevBox(left=0.46, top=0.45, right=0.54, bottom=0.53, confidence=0.88),
            decide_ms=100,
        )


class _ScriptedSystemTwoModel(ModelAdapter):
    name = "gemini-4-neon-mock"

    def __init__(self) -> None:
        self.turn = 0
        self.seen_contexts: list[list[Message]] = []

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        span_id: str | None = None,
    ) -> ModelResponse:
        self.seen_contexts.append(messages)
        self.turn += 1
        usage = TokenUsage(input_tokens=300, output_tokens=50)

        if self.turn == 1:
            return ModelResponse(
                model_name=self.name,
                text="Observe initial scene first.",
                tool_calls=[ToolCallRequest(id="c1", name="observe_screen", arguments={"reason": "check initial screen"})],
                usage=usage,
            )
        if self.turn == 2:
            return ModelResponse(
                model_name=self.name,
                text="Set plan and enter clinic.",
                tool_calls=[
                    ToolCallRequest(
                        id="c2",
                        name="update_plan",
                        arguments={
                            "current_scene": "town_overworld",
                            "steps": [
                                {"id": "s1", "title": "Enter clinic", "status": "in_progress"},
                                {"id": "s2", "title": "Collect floor coins", "status": "pending"},
                                {"id": "s3", "title": "Return to town", "status": "pending"},
                            ],
                        },
                    ),
                    ToolCallRequest(
                        id="c3",
                        name="delegate_task",
                        arguments={
                            "objective": "Enter clinic",
                            "target_description": "medical cross bubble on central church",
                            "completion_criteria": "Indoor clinic visible",
                            "mode": "ui",
                        },
                    ),
                ],
                usage=usage,
            )
        if self.turn == 3:
            return ModelResponse(
                model_name=self.name,
                text="Collect coins in clinic.",
                tool_calls=[
                    ToolCallRequest(
                        id="c4",
                        name="delegate_task",
                        arguments={
                            "objective": "Collect all copper coins on clinic floor",
                            "target_description": "stacked brown copper coins",
                            "completion_criteria": "No visible copper coins remain on clinic floor",
                            "mode": "spatial",
                        },
                    )
                ],
                usage=usage,
            )
        if self.turn == 4:
            return ModelResponse(
                model_name=self.name,
                text="Return to town.",
                tool_calls=[
                    ToolCallRequest(
                        id="c5",
                        name="delegate_task",
                        arguments={
                            "objective": "Tap return to town",
                            "target_description": "bottom-right '回城' icon",
                            "completion_criteria": "Town overworld visible",
                            "mode": "ui",
                        },
                    )
                ],
                usage=usage,
            )
        return ModelResponse(
            model_name=self.name,
            text="已完成进诊所收集铜币并返回主城。",
            tool_calls=[],
            usage=usage,
        )


def test_sash_upper_lower_and_anti_loop_guardrail() -> None:
    sash = SashMemoryManager(max_upper_milestones=3, max_lower_frames=1)
    state: dict[str, Any] = {}

    # Promote 4 milestones -> #1 (initial) is preserved, #2 slides out, #3 & #4 retained
    sash.promote_milestone(
        state, stage="init", scene="town_overworld", trigger="initial", summary="init", screenshot_ref="blobs/m1.jpg", current_event_count=1, sawtooth_reset=False
    )
    sash.promote_milestone(
        state, stage="enter", scene="clinic_indoor", trigger="scene_change", summary="entered", screenshot_ref="blobs/m2.jpg", current_event_count=3
    )
    sash.promote_milestone(
        state, stage="collect", scene="clinic_indoor", trigger="stage_done", summary="collected", screenshot_ref="blobs/m3.jpg", current_event_count=5
    )
    sash.promote_milestone(
        state, stage="back", scene="town_overworld", trigger="scene_change", summary="returned", screenshot_ref="blobs/m4.jpg", current_event_count=7
    )

    ws = sash.get_state(state)
    assert [m.milestone_id for m in ws.milestones] == [1, 3, 4]

    # Anti-loop guardrail triggers after 2 unchanged frames
    same_bytes = b"identical-frame-bytes"
    assert sash.record_turn_feedback(state, action_signature="gui:tap", frame_bytes=same_bytes) == ""
    assert sash.record_turn_feedback(state, action_signature="gui:tap", frame_bytes=same_bytes) == ""
    warn = sash.record_turn_feedback(state, action_signature="gui:tap", frame_bytes=same_bytes)
    assert "consecutive turns with unchanged screen" in warn


def test_autonomous_system_two_loop_with_4layer_memory(tmp_path: Path) -> None:
    scrcpy = _FakeScrcpy()
    jev = _FakeJev()
    blobs = BlobStore(tmp_path / "blobs")
    store = SessionStore(tmp_path / "mem.db")
    episodic = EpisodicPlaybookMemory(store)
    sash = SashMemoryManager(max_upper_milestones=4, max_lower_frames=2)
    topo = SemanticTopologyMemory()

    domain = create_live_autonomous_game_domain(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        jev_client=jev,  # type: ignore[arg-type]
        blob_store=blobs,
        sash_manager=sash,
        topology_memory=topo,
    )
    tracer = EventTracer()
    registry = ToolRegistry()
    for t in domain.tools:
        registry.register(t)
    runtime = ToolRuntime(registry, tracer, permissions=PermissionPolicy(rules=domain.permission_rules))
    ctx_engine = ContextEngine(
        system_prompt=domain.instructions,
        static_rules=domain.static_rules,
        config=ContextConfig(max_image_frames=8),
        transforms=domain.context_transforms,
    )
    model = _ScriptedSystemTwoModel()
    session = Session(domain="game_live", task="进诊所收铜币并回城")

    res = asyncio.run(
        run_agent(
            "进诊所收铜币并回城",
            session=session,
            model=model,
            context_builder=ctx_engine,
            tool_runtime=runtime,
            tracer=tracer,
            budget=Budget(max_steps=8, max_wall_seconds=30.0),
            cancel=CancellationToken(),
            memory=episodic,
            checkpoint_hook=store,
        )
    )

    assert res.session.status == "completed"
    assert res.session.step == 5

    # Verify Layer 2 (Upper Sash visual milestones) & Layer 3 (Dynamic scene topology) appeared in context
    turn3_texts = "\n".join(m.text for m in model.seen_contexts[2])
    assert "SASH Upper Sash" in turn3_texts
    assert "clinic_indoor" in turn3_texts
    assert "Spatial Hint [copper_coins]" in turn3_texts

    # Verify Layer 4 (Episodic Playbook) persisted into SQLite and is retrievable on next task
    recalled = episodic.retrieve_context("进诊所收铜币", domain="game_live")
    assert "Verified Past Playbooks" in recalled
    assert "Milestones:" in recalled
