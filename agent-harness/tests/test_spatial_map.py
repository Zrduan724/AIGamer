from __future__ import annotations

import asyncio
import math
from typing import Any

import cv2
import numpy as np

from core.budget import CancellationToken
from core.events import EventTracer
from core.subloop import run_subloop
from domains.game.controller.tactical_controller import TacticalController
from domains.game.controller.tactical_policy import (
    BoxLocateReading,
    ConditionCheckReading,
    OpenDirectionReading,
    PopupCheckReading,
    TacticalTaskSpec,
)
from domains.game.env.scrcpy_client import ScrcpyFrame
from domains.game.memory.spatial_map import SpatialMapMemory


def _textured_world(w: int = 1600, h: int = 1800) -> np.ndarray:
    """Create a rich textured top-down room world with floor tiles, props, and walls."""
    rng = np.random.default_rng(7)
    world = np.full((h, w, 3), 88, dtype=np.uint8)
    # Realistic floor tile seams across the entire walkable area
    for gx in range(0, w, 64):
        cv2.line(world, (gx, 0), (gx, h), (70, 72, 74), 1)
    for gy in range(0, h, 64):
        cv2.line(world, (0, gy), (w, gy), (70, 72, 74), 1)
    for _ in range(1300):
        x = int(rng.integers(20, w - 20))
        y = int(rng.integers(20, h - 20))
        col = tuple(int(c) for c in rng.integers(55, 135, size=3))
        cv2.circle(world, (x, y), int(rng.integers(3, 9)), col, -1)
    # Dark thick U-shaped west alcove wall: west wall at x=[240..285], north wall at y=[720..765, x<=620]
    # Only exit from (450, 880) is EAST (x > 620)!
    cv2.rectangle(world, (0, 720), (620, 765), (20, 18, 16), -1)
    cv2.rectangle(world, (240, 500), (285, 1150), (20, 18, 16), -1)
    return world


def test_spatial_map_records_pan_and_plans_astar_around_walls() -> None:
    world = _textured_world(1400, 1600)
    sm = SpatialMapMemory(canvas_w=1600, canvas_h=1800, cell_px=20)

    def crop_at(cx: int, cy: int) -> np.ndarray:
        return world[cy - 540 : cy + 540, cx - 248 : cx + 248].copy()

    # Avatar starts at (500, 960); camera pans smoothly to (500, 560) directly across the dark wall!
    pan_poses = [
        (500, 960),
        (500, 860),
        (500, 760),
        (500, 660),
        (500, 560),
        (500, 560),
        (500, 690),
        (500, 825),
        (500, 960),
    ]
    samples = [crop_at(x, y) for x, y in pan_poses[:-1]]
    vec = sm.record_pan_sequence(samples, peak_idx=4, terminal_bgr=crop_at(*pan_poses[-1]), target_label="herb_pad")
    assert vec is not None
    dx, dy, deg = vec
    assert abs(dx) < 35.0
    assert dy < -300.0
    assert deg < 25.0 or deg > 335.0
    assert sm.target_xy is not None

    # Now record an obstacle directly north of avatar at angle=0 -> A* must route around the wall!
    sm.record_obstacle(angle_deg=0.0, offset_px=30.0)
    path = sm.plan_world_path()
    assert len(path) >= 3
    # At least one intermediate waypoint must sidestep laterally away from x=0
    assert max(abs(px - sm.avatar_xy[0]) for px, _ in path) > 25.0

    # Bird's-eye JPEG & OccupancyGrid JPEG render cleanly
    jpg = sm.render_birdseye_jpeg(planned_path=path)
    occ_jpg = sm.render_occupancy_jpeg(planned_path=path)
    assert jpg is not None and len(jpg) > 1000
    assert occ_jpg is not None and len(occ_jpg) > 1000


class _WorldSimScrcpy:
    """
    2D virtual world simulator with an impenetrable wall blocking x in [120..620] at y in [700..775].
    Avatar starts at (450, 880) south of the wall; target is at (450, 520) north of the wall.
    The ONLY way to reach (450, 520) is to detour EAST past x > 620, go NORTH, then go WEST!
    """

    screen_width = 496
    screen_height = 1080

    def __init__(self) -> None:
        self.world = _textured_world(1600, 1800)
        self.ax = 450.0
        self.ay = 880.0
        self._hold_angle: float | None = None
        self._hold_strength: float = 0.0
        self._last_touch_step_ts: float = 0.0

    def _advance_physics(self) -> None:
        import time

        now = time.monotonic()
        if self._hold_angle is not None and self._hold_strength > 0.1:
            if self._last_touch_step_ts == 0.0:
                self._last_touch_step_ts = now - 0.015
            dt = max(0.0, now - self._last_touch_step_ts)
            if dt <= 0.0:
                return
            self._last_touch_step_ts = now
            step = min(14.0, dt * 320.0)
            rad = math.radians(self._hold_angle)
            nx = self.ax + math.sin(rad) * step
            ny = self.ay - math.cos(rad) * step
            in_wall = ((nx <= 620.0) and (705.0 <= ny <= 775.0)) or (nx <= 305.0)
            if not in_wall:
                self.ax = max(310.0, min(1250.0, nx))
                self.ay = max(350.0, min(1200.0, ny))
        else:
            self._last_touch_step_ts = 0.0

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
        self._advance_physics()
        x0 = max(0, min(self.world.shape[1] - 496, int(round(self.ax - 248))))
        y0 = max(0, min(self.world.shape[0] - 1080, int(round(self.ay - 540))))
        crop = self.world[y0 : y0 + 1080, x0 : x0 + 496]
        return ScrcpyFrame(
            bgr=crop.copy() if copy else crop,
            width=496,
            height=1080,
            timestamp=0.0,
            frame_index=1,
        )

    def tap(self, x: int, y: int, **_: Any) -> None:
        pass

    def swipe(self, x1: int, y1: int, x2: int, y2: int, **_: Any) -> None:
        pass

    def inject_touch(self, action: int, x: int, y: int, **_: Any) -> None:
        # Advance physics strictly on JoystickDriver's motor ticks (25Hz), NOT on passive frame reads!
        if action == 1:  # UP
            self._hold_angle = None
            self._hold_strength = 0.0
            return
        dx = x - 248.0
        dy = y - 756.0
        dist = math.hypot(dx, dy)
        if dist < 5.0:
            self._hold_angle = None
            self._hold_strength = 0.0
        else:
            self._hold_angle = math.degrees(math.atan2(dx, -dy)) % 360.0
            self._hold_strength = min(1.0, dist / 60.0)


class _NullVisualSensor:
    name = "null_sensor"

    async def locate_box(self, *_: Any, **__: Any) -> BoxLocateReading:
        return BoxLocateReading(False, 0.1, None, None, 0.0, 0.0, 10)

    async def check_popup(self, *_: Any, **__: Any) -> PopupCheckReading:
        return PopupCheckReading(False, 0.02, None, 0.0, 10)

    async def check_condition(self, *_: Any, **__: Any) -> ConditionCheckReading:
        return ConditionCheckReading(False, 0.1, 10)

    async def pick_open_direction(self, *_: Any, **__: Any) -> OpenDirectionReading:
        return OpenDirectionReading(None, 0.0, {}, 10)


def test_navigate_to_target_routes_around_blocking_wall_via_slam_astar() -> None:
    sc = _WorldSimScrcpy()
    sm = SpatialMapMemory()
    sm.observe_avatar_frame(sc.get_latest_frame().bgr, scene="clinic_indoor")

    # Target sits directly north across the wall (dx=0, dy=-360px) -> direct walk fails,
    # A* updates obstacle memory and routes around x>620 to arrive cleanly!
    ctrl = TacticalController(
        scrcpy_client=sc,  # type: ignore[arg-type]
        policy=_NullVisualSensor(),
        task=TacticalTaskSpec(
            objective="Navigate around wall to offscreen target pad",
            target_description="herb pad",
            completion_criteria="pad reached",
            skill="navigate_to_target",
            target_world_delta_px=(0.0, -360.0),
            dwell_seconds=0.01,
            settle_delay_s=0.01,
        ),
        spatial_map=sm,
        waypoint_tick_ms=10,
        max_waypoint_ticks=40,
    )
    res = asyncio.run(
        run_subloop(
            ctrl,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=18,
            timeout_seconds=15.0,
        )
    )
    assert res.status == "success", res.reason
    assert "nav_arrived_world_target" in res.reason
    # Avatar actually reached near (450, 520) on the other side of the wall!
    assert math.hypot(sc.ax - 450.0, sc.ay - 520.0) <= 75.0
    # And confirm the world map & occupancy grid show obstacle memory and stitched canvas
    assert sm.render_birdseye_jpeg() is not None
    assert sm.render_occupancy_jpeg() is not None


def test_cross_session_map_persistence_relocalization_and_landmark_navigation(tmp_path) -> None:
    """
    Verify full cross-session SLAM reuse:
    1) Session A walks around the wall, discovers the route, and registers semantic landmarks.
    2) Map saves to disk under `runs/maps/<game_id>/<scene>/`.
    3) Session B starts fresh from a different location on the map, auto-loads & relocalizes
       from a single frame, and immediately navigates to '药膳厅' by `target_landmark` name!
    """
    sc_a = _WorldSimScrcpy()
    sm_a = SpatialMapMemory(map_root_dir=tmp_path, game_id="last_asylum")
    sm_a.observe_avatar_frame(sc_a.get_latest_frame().bgr, scene="clinic_indoor")

    # Session A explores across the wall and saves landmark '药膳厅' at (450, 520) -> delta=(0, -360)
    ctrl_a = TacticalController(
        scrcpy_client=sc_a,  # type: ignore[arg-type]
        policy=_NullVisualSensor(),
        task=TacticalTaskSpec(
            objective="Explore and mark 药膳厅",
            target_description="药膳厅",
            completion_criteria="arrived",
            skill="navigate_to_target",
            target_world_delta_px=(0.0, -360.0),
            dwell_seconds=0.01,
            settle_delay_s=0.01,
        ),
        spatial_map=sm_a,
        waypoint_tick_ms=10,
        max_waypoint_ticks=40,
    )
    res_a = asyncio.run(
        run_subloop(
            ctrl_a,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=18,
            timeout_seconds=15.0,
        )
    )
    assert res_a.status == "success", res_a.reason
    sm_a.register_landmark("药膳厅", world_xy=(0.0, -360.0), aliases=["herb_hall"])
    saved_dir = sm_a.save_active_scene()
    assert saved_dir is not None and (saved_dir / "keyframes.npz").exists()

    # Session B starts at a different spot (680, 900) east of the wall
    sc_b = _WorldSimScrcpy()
    sc_b.ax = 680.0
    sc_b.ay = 900.0
    sm_b = SpatialMapMemory(map_root_dir=tmp_path, game_id="last_asylum")
    sm_b.observe_avatar_frame(sc_b.get_latest_frame().bgr, scene="clinic_indoor")
    assert sm_b.loaded_from_disk is True
    assert sm_b.resolve_landmark("herb_hall") is not None
    # Relocalized close to true offset (680 - 450 = +230, 900 - 880 = +20)
    assert math.hypot(sm_b.avatar_xy[0] - 230.0, sm_b.avatar_xy[1] - 20.0) <= 45.0

    # Session B commands `navigate_to_target` purely by `target_landmark="药膳厅"`
    ctrl_b = TacticalController(
        scrcpy_client=sc_b,  # type: ignore[arg-type]
        policy=_NullVisualSensor(),
        task=TacticalTaskSpec(
            objective="Go to 药膳厅",
            target_description="药膳厅",
            completion_criteria="arrived",
            skill="navigate_to_target",
            target_landmark="药膳厅",
            dwell_seconds=0.01,
            settle_delay_s=0.01,
        ),
        spatial_map=sm_b,
        waypoint_tick_ms=10,
        max_waypoint_ticks=40,
    )
    res_b = asyncio.run(
        run_subloop(
            ctrl_b,
            tracer=EventTracer(),
            parent_span_id=None,
            cancel=CancellationToken(),
            max_steps=14,
            timeout_seconds=15.0,
        )
    )
    assert res_b.status == "success", res_b.reason
    assert math.hypot(sc_b.ax - 450.0, sc_b.ay - 520.0) <= 75.0


def test_occupancy_grid_decays_transient_obstacle_when_walked_through() -> None:
    world = _textured_world(1200, 1400)
    sm = SpatialMapMemory(canvas_w=1600, canvas_h=1800, cell_px=20)
    sm.observe_avatar_frame(world[360:1440, 352:848][:1080, :496].copy(), scene="clinic_indoor")

    # Record a transient obstacle hit north of avatar (0, -26)
    sm.record_obstacle(angle_deg=0.0, offset_px=26.0)
    r, c = sm._world_to_rc(0.0, -26.0)
    assert sm.blocked_hits[r, c] >= 1.0

    # Later the NPC moves and the avatar walks smoothly across (0, -26) -> blocked_hits decays!
    sm._carve_free_segment((0.0, 0.0), (0.0, -60.0))
    sm._carve_free_segment((0.0, 0.0), (0.0, -60.0))
    assert sm.free_hits[r, c] >= 2.0
    assert sm.blocked_hits[r, c] == 0.0


def test_tap_ui_scene_isolation_and_closed_loop_pan_invariants(tmp_path) -> None:
    """
    Verify the 3 clean SLAM pipeline invariants:
    1) Closed-loop camera pan inside the same non-modal scene feeds `record_pan_sequence`,
       attaches Bird's-Eye & OccupancyGrid, and NEVER pollutes permanent `landmarks`.
    2) Cross-scene transition (`town_overworld -> clinic_indoor`) switches/isolates the map
       and NEVER feeds transition frames into the previous scene's map.
    3) Modal overlay (`modal_popup`) freezes SLAM updates completely.
    """
    from core.events import EventTracer
    from domains.game.domain import create_live_autonomous_game_domain
    from domains.game.profile import load_game_profile
    from domains.game.tools.controller_tools import get_spatial_map
    from models.llm.scripted import make_tool_call
    from storage.blob_store import BlobStore
    from tools.registry import ToolRegistry
    from tools.runtime import ToolRuntime

    world_clinic = _textured_world(1600, 1800)
    # Distinct outdoor overworld (different brightness & patterns)
    rng = np.random.default_rng(99)
    world_town = np.full((1400, 1200, 3), 120, dtype=np.uint8)
    for _ in range(800):
        cv2.rectangle(
            world_town,
            (int(rng.integers(20, 1100)), int(rng.integers(20, 1300))),
            (int(rng.integers(40, 1150)), int(rng.integers(40, 1350))),
            tuple(int(c) for c in rng.integers(80, 180, size=3)),
            2,
        )

    class _SceneSwitchingScrcpy:
        screen_width = 496
        screen_height = 1080

        def __init__(self) -> None:
            self.mode = "clinic_pan"
            self.t0 = 0.0

        def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
            import time

            dt = time.monotonic() - self.t0
            if self.mode == "clinic_pan":
                # Smooth closed-loop pan north-west then return to (500, 960)
                if dt < 0.08:
                    cx, cy = 500, 960
                elif dt < 0.16:
                    cx, cy = 500, 760
                elif dt < 0.28:
                    cx, cy = 500, 560
                elif dt < 0.36:
                    cx, cy = 500, 760
                else:
                    cx, cy = 500, 960
                bgr = world_clinic[cy - 540 : cy + 540, cx - 248 : cx + 248].copy()
                if cy < 700:
                    # Distinct upper room interior so transient MAD exceeds 15.0 like real clinic rooms
                    cv2.rectangle(bgr, (50, 260), (446, 760), (145, 130, 110), -1)
                    cv2.circle(bgr, (248, 520), 65, (60, 190, 90), -1)
            elif self.mode == "town":
                bgr = world_town[100:1180, 300:796].copy()
            elif self.mode == "modal":
                # Draw big opaque bright modal card over center
                bgr = world_clinic[420:1500, 252:748].copy()
                cv2.rectangle(bgr, (40, 240), (456, 840), (235, 225, 210), -1)
            else:
                bgr = world_clinic[420:1500, 252:748].copy()
            return ScrcpyFrame(bgr=bgr, width=496, height=1080, timestamp=time.monotonic(), frame_index=1)

        def tap(self, x: int, y: int, **_: Any) -> None:
            import time

            self.t0 = time.monotonic()

        def swipe(self, *_: Any, **__: Any) -> None:
            pass

    class _SceneClassifierJev:
        model = "jev-test"

        def __init__(self) -> None:
            self.active_scene = "clinic_indoor"

        async def check_state(self, **_: Any) -> tuple[dict[str, float], int]:
            return {self.active_scene: 0.95}, 10

    sc = _SceneSwitchingScrcpy()
    jev = _SceneClassifierJev()
    blobs = BlobStore(tmp_path / "blobs")
    map_dir = tmp_path / "maps"
    dom = create_live_autonomous_game_domain(
        scrcpy_client=sc,  # type: ignore[arg-type]
        jev_client=jev,  # type: ignore[arg-type]
        blob_store=blobs,
        profile=load_game_profile("last_asylum"),
        map_root_dir=map_dir,
    )
    reg = ToolRegistry()
    dom.register_into(reg)
    runtime = ToolRuntime(reg, EventTracer())
    sess_state: dict[str, Any] = {}

    async def _run() -> None:
        # 1. Observe in clinic_indoor
        r1 = await runtime.execute(make_tool_call("o1", "observe_screen"), session_state=sess_state)
        assert r1.ok
        sm = get_spatial_map(sess_state)
        assert sm.scene == "clinic_indoor"
        assert len(sm.keyframes) == 1

        # 2. Same-scene closed-loop pan -> sets target_xy, emits Bird's-Eye map, NO permanent landmark!
        r2 = await runtime.execute(
            make_tool_call(
                "t1",
                "tap_ui",
                x_norm=0.25,
                y_norm=0.87,
                reason="Tap bottom-left quest banner",
                settle_seconds=0.45,
            ),
            session_state=sess_state,
        )
        assert r2.ok
        assert r2.data["spatial_map_ref"] is not None
        assert sm.target_xy is not None and sm.target_xy[1] < -250.0
        assert len(sm.landmarks) == 0  # Invariant 3: tap_ui must NOT pollute permanent landmarks!

        # 3. Tap opens modal_popup -> SLAM stays frozen on clinic_indoor (modal card NOT pasted!)
        sc.mode = "modal"
        jev.active_scene = "modal_popup"
        kf_before_modal = len(sm.keyframes)
        r3 = await runtime.execute(
            make_tool_call("t2", "tap_ui", x_norm=0.5, y_norm=0.5, reason="Tap button opening modal", settle_seconds=0.15),
            session_state=sess_state,
        )
        assert r3.ok
        assert r3.data["spatial_map_ref"] is None
        assert sm.scene == "clinic_indoor"
        assert len(sm.keyframes) == kf_before_modal

        # 4. Cross-scene transition to town_overworld -> saves clinic_indoor cleanly and switches map!
        sc.mode = "town"
        jev.active_scene = "town_overworld"
        r4 = await runtime.execute(
            make_tool_call("t3", "tap_ui", x_norm=0.89, y_norm=0.94, reason="Return to town overworld", settle_seconds=0.15),
            session_state=sess_state,
        )
        assert r4.ok
        assert r4.data["spatial_map_ref"] is None
        assert sm.scene == "town_overworld"
        assert (map_dir / "last_asylum" / "clinic_indoor" / "meta.json").exists()

    asyncio.run(_run())
