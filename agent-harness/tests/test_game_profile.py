from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from domains.game.controller.tactical_controller import TacticalController
from domains.game.controller.tactical_policy import JevTacticalPolicy, TacticalTaskSpec
from domains.game.domain import create_live_autonomous_game_domain
from domains.game.env.scrcpy_driver import ScrcpyFrame
from domains.game.memory.topology_memory import SemanticTopologyMemory
from domains.game.perception.motion import MotionStateEstimator
from domains.game.profile import GameProfile, load_game_profile
from storage.blob_store import BlobStore


class _NullScrcpy:
    screen_width = 496
    screen_height = 1080

    def get_latest_frame(self, *, copy: bool = True) -> ScrcpyFrame:
        return ScrcpyFrame(
            bgr=np.full((1080, 496, 3), 90, dtype=np.uint8),
            width=496,
            height=1080,
            timestamp=0.0,
            frame_index=1,
        )


class _NullJev:
    model = "jev-mock"

    async def check_state(self, **_: object):
        return {}, 0


def test_load_last_asylum_profile_from_name_and_yaml() -> None:
    p = load_game_profile("last_asylum")
    assert p.game_id == "last_asylum"
    assert "clinic_indoor" in p.scenes
    assert p.scenes["modal_popup"].is_modal is True
    assert p.joystick.anchor_norm == (0.50, 0.70)

    by_path = GameProfile.from_yaml(
        Path(__file__).resolve().parents[1] / "domains" / "game" / "profiles" / "last_asylum.yaml"
    )
    assert by_path.game_name == p.game_name


def test_generic_profile_has_no_game_specific_knowledge() -> None:
    g = load_game_profile("generic")
    assert g.game_id == "generic"
    assert "clinic_indoor" not in g.scenes
    assert g.scenes["modal_popup"].is_modal is True
    assert g.perception.popup_banner.enabled is False
    # Scene probe questions are generated dynamically from YAML scenes
    qs = g.scene_probe_questions()
    assert "gameplay" in qs and "modal_popup" in qs


def test_profile_scene_probe_questions_are_dynamic() -> None:
    p = load_game_profile("last_asylum")
    qs = p.scene_probe_questions()
    assert set(qs.keys()) == {"town_overworld", "clinic_indoor", "modal_popup", "exploration_map", "combat_battle"}
    # No game string should be hardcoded in Python; questions come from YAML
    assert "red-roofed clinic" in qs["town_overworld"]


def test_profile_classify_scene_prioritizes_modal() -> None:
    p = load_game_profile("last_asylum")
    # High modal prob wins even when another scene also high
    assert p.classify_scene({"town_overworld": 0.9, "modal_popup": 0.7}) == "modal_popup"
    assert p.classify_scene({"town_overworld": 0.12, "clinic_indoor": 0.91}) == "clinic_indoor"
    assert p.classify_scene({"town_overworld": 0.98, "clinic_indoor": 0.08}) == "town_overworld"
    assert p.classify_scene({"town_overworld": 0.20, "clinic_indoor": 0.22}) == "unknown"
    # Clinic south gate overlooking trees: even if exploration_map scores slightly higher,
    # clinic_indoor priority (18 > 12) prevents misclassifying the clinic as exploration_map.
    assert p.classify_scene({"clinic_indoor": 0.58, "exploration_map": 0.64}) == "clinic_indoor"

    g = load_game_profile("generic")
    assert g.classify_scene({"gameplay": 0.88, "modal_popup": 0.10}) == "gameplay"
    assert g.classify_scene({"gameplay": 0.30, "modal_popup": 0.90}) == "modal_popup"


def test_motion_estimator_picks_up_profile_banner_config() -> None:
    p = load_game_profile("last_asylum")
    est = MotionStateEstimator(banner_config=p.perception.popup_banner.model_dump())
    assert est.banner_config["enabled"] is True

    g = load_game_profile("generic")
    est_g = MotionStateEstimator(banner_config=g.perception.popup_banner.model_dump())
    assert est_g.banner_config["enabled"] is False


def test_tactical_task_inherits_profile_popup_hints() -> None:
    p = load_game_profile("last_asylum")
    task = TacticalTaskSpec(
        objective="Claim offline income",
        target_description="yellow claim button",
        completion_criteria="popup closed",
        mode="ui",
        popup_examples_hint=p.perception.popup_examples_hint,
        popup_close_hint=p.perception.popup_close_hint,
    )
    assert "领取" in task.popup_close_hint
    assert "离线收入" in task.popup_examples_hint


def test_live_domain_metadata_and_instructions_follow_profile(tmp_path: Path) -> None:
    blobs = BlobStore(tmp_path / "blobs")
    scrcpy = _NullScrcpy()
    jev = _NullJev()

    dom = create_live_autonomous_game_domain(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        jev_client=jev,  # type: ignore[arg-type]
        blob_store=blobs,
        profile="last_asylum",
    )
    assert dom.metadata["game_id"] == "last_asylum"
    assert "Last Asylum" in dom.instructions
    assert "clinic_indoor" in dom.instructions

    dom_g = create_live_autonomous_game_domain(
        scrcpy_client=scrcpy,  # type: ignore[arg-type]
        jev_client=jev,  # type: ignore[arg-type]
        blob_store=blobs,
        profile="generic",
    )
    assert dom_g.metadata["game_id"] == "generic"
    assert "Zero-Prior" in dom_g.instructions
    assert "clinic_indoor" not in dom_g.instructions


def test_semantic_topology_memory_renders_from_profile() -> None:
    p = load_game_profile("last_asylum")
    mem = SemanticTopologyMemory(profile=p)
    txt = mem.lookup_for_scene("clinic_indoor")
    assert "Last Asylum" in txt
    assert "copper_coins" in txt
    assert "recruit_board" in txt

    g = load_game_profile("generic")
    mem_g = SemanticTopologyMemory(profile=g)
    txt_g = mem_g.lookup_for_scene("gameplay")
    assert "Generic Mobile Game" in txt_g
    assert "copper_coins" not in txt_g


def test_tactical_controller_accepts_custom_profile_hints(tmp_path: Path) -> None:
    task = TacticalTaskSpec(
        objective="x",
        target_description="y",
        completion_criteria="z",
        mode="ui",
        popup_examples_hint="a modal notice",
        popup_close_hint="the OK button",
    )
    ctrl = TacticalController(
        scrcpy_client=_NullScrcpy(),  # type: ignore[arg-type]
        policy=JevTacticalPolicy(_NullJev()),  # type: ignore[arg-type]
        task=task,
    )
    assert ctrl.task.popup_close_hint == "the OK button"
