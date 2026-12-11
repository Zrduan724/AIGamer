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
from domains.game.controller.jev_client import JevBox
from domains.game.domain import create_live_autonomous_game_domain
from domains.game.env.scrcpy_client import ScrcpyFrame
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
            "visible_prob": 0.92,
            "risky_prob": 0.0,
            "target_box": JevBox(left=0.46, top=0.45, right=0.54, bottom=0.53, confidence=0.88),
            "decide_ms": 80,
        }

    async def check_condition(self, **_: Any) -> dict[str, Any]:
        return {"prob": 0.94, "decide_ms": 80}

    async def pick_open_direction(self, **_: Any) -> dict[str, Any]:
        return {"direction": "move_S", "confidence": 0.85, "probabilities": {"move_S": 0.85}, "decide_ms": 80}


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
                text="Return to town and mark checklist complete.",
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
                    ),
                    ToolCallRequest(
                        id="c6",
                        name="update_plan",
                        arguments={
                            "current_scene": "town_overworld",
                            "steps": [
                                {"id": "s1", "title": "Enter clinic", "status": "completed"},
                                {"id": "s2", "title": "Collect floor coins", "status": "completed"},
                                {"id": "s3", "title": "Return to town", "status": "completed"},
                            ],
                        },
                    ),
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
    import cv2

    sash = SashMemoryManager(max_upper_milestones=3, max_lower_frames=1)
    state: dict[str, Any] = {}

    # Build distinct synthetic frames so diversity-aware eviction can distinguish them
    f_init = np.full((120, 80, 3), 40, dtype=np.uint8)
    f_scene = np.full((120, 80, 3), 140, dtype=np.uint8)
    f_err1 = np.full((120, 80, 3), 210, dtype=np.uint8)
    f_err2 = np.full((120, 80, 3), 212, dtype=np.uint8)  # nearly identical duplicate error

    # Promote initial, scene_change, and two identical escalations -> duplicate escalation deduplicates,
    # keeping initial (#1) and scene_change (#2) alive instead of letting duplicate errors wipe out map anchors!
    sash.promote_milestone(
        state, stage="init", scene="town_overworld", trigger="initial", summary="init", screenshot_ref="blobs/m1.jpg", current_event_count=1, sawtooth_reset=False, frame_or_bytes=f_init
    )
    sash.promote_milestone(
        state, stage="enter", scene="clinic_indoor", trigger="scene_change", summary="entered", screenshot_ref="blobs/m2.jpg", current_event_count=3, frame_or_bytes=f_scene
    )
    sash.promote_milestone(
        state, stage="stuck1", scene="clinic_indoor", trigger="escalation", summary="stuck1", screenshot_ref="blobs/m3.jpg", current_event_count=5, sawtooth_reset=False, frame_or_bytes=f_err1
    )
    sash.promote_milestone(
        state, stage="stuck2", scene="clinic_indoor", trigger="escalation", summary="stuck2", screenshot_ref="blobs/m4.jpg", current_event_count=7, sawtooth_reset=False, frame_or_bytes=f_err2
    )

    ws = sash.get_state(state)
    assert [m.milestone_id for m in ws.milestones] == [1, 2, 4]

    # Perceptual anti-loop guardrail ignores minor HUD countdown flicker (1-pixel change) and catches stagnation!
    frame_a = np.full((200, 120, 3), 90, dtype=np.uint8)
    cv2.rectangle(frame_a, (20, 40), (100, 150), (180, 140, 80), -1)
    frame_b = frame_a.copy()
    frame_b[5:15, 5:25] = 240  # simulated HUD countdown digit tick
    ok1, buf_a = cv2.imencode(".jpg", frame_a)
    ok2, buf_b = cv2.imencode(".jpg", frame_b)
    assert ok1 and ok2

    assert sash.record_turn_feedback(state, action_signature="tap:0.20:0.86", frame_bytes=buf_a.tobytes()) == ""
    assert sash.record_turn_feedback(state, action_signature="tap:0.21:0.86", frame_bytes=buf_b.tobytes()) == ""
    warn = sash.record_turn_feedback(state, action_signature="tap:0.20:0.86", frame_bytes=buf_a.tobytes())
    assert "visually stagnant turns" in warn


def test_sash_layout_puts_working_tail_at_end_and_slices_sawtooth_segment(tmp_path: Path) -> None:
    from models.llm.anthropic_adapter import AnthropicMessagesAdapter

    sash = SashMemoryManager(max_upper_milestones=4, max_lower_frames=2)
    sess = Session(domain="game_live", task="Unlock herb kitchen")
    sess.add_user_message("Unlock herb kitchen")
    sess.append_model_response(
        ModelResponse(
            model_name="deepseek-v4-flash",
            tool_calls=[ToolCallRequest(id="c1", name="tap_ui", arguments={"x_norm": 0.5, "y_norm": 0.5})],
        )
    )
    from tools.schema import ToolResult
    sess.append_tool_result("c1", "tap_ui", ToolResult(ok=True, output="old step", image_refs=["blobs/old.jpg"]))
    # Meeting Rail sawtooth reset at index 3
    sash.promote_milestone(
        sess.state,
        stage="scene1",
        scene="clinic_indoor",
        trigger="scene_change",
        summary="Entered clinic",
        screenshot_ref="blobs/m1.jpg",
        current_event_count=len(sess.events),
        sawtooth_reset=True,
    )
    sess.append_model_response(
        ModelResponse(
            model_name="deepseek-v4-flash",
            tool_calls=[ToolCallRequest(id="c2", name="observe_screen", arguments={})],
        )
    )
    sess.append_tool_result("c2", "observe_screen", ToolResult(ok=True, output="new step", image_refs=["blobs/new.jpg"]))

    ctx_engine = ContextEngine(
        system_prompt="STATIC_SYSTEM_PROMPT",
        config=ContextConfig(max_image_frames=16, compact_threshold_messages=1000),
        transforms=[SashContextTransform(sash_manager=sash, topology_lookup=lambda sc, t: f"TOPO:{sc}")],
    )
    projected = ctx_engine.build(sess)
    # Only static system message stays role=system; WorkingState moved to trailing user message!
    assert [m.role for m in projected if m.role == "system"] == ["system"]
    assert projected[-1].metadata.get("sash") == "working_tail"
    assert "Working State" in projected[-1].text
    assert "TOPO:clinic_indoor" in projected[-1].text
    # Old segment before sawtooth boundary was sliced out!
    joined_body = "\n".join(m.text for m in projected[1:-1])
    assert "old step" not in joined_body
    assert "new step" in joined_body

    # Verify AnthropicMessagesAdapter keeps payload["system"] strictly immutable (only STATIC_SYSTEM_PROMPT)
    blob_dir = tmp_path / "blobs"
    blob_dir.mkdir()
    for fn in ("m1.jpg", "new.jpg"):
        (blob_dir / fn).write_bytes(b"\xff\xd8\xff\xe0fakejpg")
    adapter = AnthropicMessagesAdapter(model="deepseek-v4-flash", api_key="k", blob_root=blob_dir)
    payload = adapter._to_anthropic_payload(projected)
    assert len(payload["system"]) == 1
    assert payload["system"][0]["text"] == "STATIC_SYSTEM_PROMPT"

    # Verify milestone semantic backfill: once S2 observes the milestone and emits text,
    # the next projection embeds S2's semantic summary right on the milestone!
    assert any("S2 Observed:" in m.text for m in projected if m.metadata.get("sash") == "upper") is False
    sess.append_model_response(
        ModelResponse(
            model_name="deepseek-v4-flash",
            text="我看到诊所上方走廊尽头左侧有药膳厅建造地垫。",
            tool_calls=[ToolCallRequest(id="c3", name="observe_screen", arguments={})],
        )
    )
    projected2 = ctx_engine.build(sess)
    upper_texts = "\n".join(m.text for m in projected2 if m.metadata.get("sash") == "upper")
    assert "S2 Observed: 我看到诊所上方走廊尽头左侧有药膳厅建造地垫。" in upper_texts


def test_budget_summary_cache_hit_ratio_uses_total_prompt_tokens() -> None:
    from core.budget import TokenUsage

    b = Budget()
    b.record(TokenUsage(input_tokens=5000, cached_input_tokens=15000, output_tokens=200))
    s = b.summary()
    assert s["cache_hit_ratio"] == 0.75


def test_transient_window_sampler_captures_brief_camera_pan() -> None:
    from domains.game.tools.controller_tools import TransientWindowSampler

    class _PanningScrcpy:
        def __init__(self) -> None:
            self.idx = 0
            self.quiet = np.full((240, 120, 3), 75, dtype=np.uint8)
            self.panned = np.full((240, 120, 3), 210, dtype=np.uint8)

        def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
            self.idx += 1
            # Frames 2..3 briefly show the panned target pad before snapping back to quiet
            bgr = self.panned if self.idx in (2, 3) else self.quiet
            return ScrcpyFrame(bgr=bgr.copy() if copy else bgr, width=120, height=240, timestamp=0.0, frame_index=self.idx)

    async def _run() -> Any:
        sc = _PanningScrcpy()
        sampler = TransientWindowSampler(sc, sample_interval_s=0.02, min_mad_threshold=20.0)  # type: ignore[arg-type]
        sampler.start()
        await asyncio.sleep(0.10)
        return await sampler.stop_and_pick_peak(sc.quiet)

    peak = asyncio.run(_run())
    assert peak is not None
    rel_s, peak_bgr, mad = peak
    assert mad > 100.0
    assert float(peak_bgr.mean()) > 200.0


def test_transient_window_sampler_estimates_northwest_pan_vector() -> None:
    import cv2
    from domains.game.tools.controller_tools import TransientWindowSampler

    rng = np.random.default_rng(11)
    world = np.full((600, 500, 3), 80, dtype=np.uint8)
    for _ in range(180):
        cv2.circle(
            world,
            (int(rng.integers(20, 480)), int(rng.integers(20, 580))),
            int(rng.integers(6, 15)),
            tuple(int(c) for c in rng.integers(40, 220, size=3)),
            -1,
        )

    # Smooth pan northwest (-120px X, -160px Y) then smooth return to avatar
    offsets = [(0, 0), (-30, -40), (-60, -80), (-90, -120), (-120, -160), (-90, -120), (-60, -80), (-30, -40), (0, 0)]

    def crop(ox: int, oy: int) -> np.ndarray:
        x0 = 150 + ox
        y0 = 180 + oy
        return world[y0 : y0 + 260, x0 : x0 + 220].copy()

    class _SmoothPanScrcpy:
        def __init__(self) -> None:
            self.i = 0

        def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
            ox, oy = offsets[min(self.i, len(offsets) - 1)]
            self.i += 1
            bgr = crop(ox, oy)
            return ScrcpyFrame(bgr=bgr, width=220, height=260, timestamp=0.0, frame_index=self.i)

    async def _run() -> Any:
        sc = _SmoothPanScrcpy()
        sampler = TransientWindowSampler(sc, sample_interval_s=0.015, min_mad_threshold=10.0)  # type: ignore[arg-type]
        sampler.start()
        await asyncio.sleep(0.18)
        peak = await sampler.stop_and_pick_peak(crop(0, 0))
        return peak, sampler.last_pan_vector

    peak, vec = asyncio.run(_run())
    assert peak is not None
    assert vec is not None
    dx, dy, deg = vec
    assert dx < -40.0 and dy < -50.0
    assert 300.0 <= deg <= 350.0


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

    # Verify per-step SASH context_snapshot was captured on model.completed trace events
    model_events = [e for e in tracer.events if e.type == "model.completed"]
    assert len(model_events) == 5
    assert "context_snapshot" in model_events[2].payload
    snap = model_events[2].payload["context_snapshot"]
    assert snap["scene"] == "clinic_indoor"
    assert len(snap["milestones"]) >= 1
