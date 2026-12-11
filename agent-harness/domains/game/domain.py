from __future__ import annotations

from pathlib import Path

from core.domain import DomainExtension
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.tactical_policy import VisualSensor
from domains.game.env.scrcpy_client import ScrcpyClient
from domains.game.instructions.prompts import build_system_two_prompt
from domains.game.memory.sash_memory import SashContextTransform, SashMemoryManager
from domains.game.memory.topology_memory import SemanticTopologyMemory
from domains.game.policies.rules import game_high_risk_permission_rule
from domains.game.profile import GameProfile, load_game_profile
from domains.game.tools.controller_tools import (
    build_atomic_fallback_tools,
    build_delegate_task_tool,
    build_observe_screen_tool,
    build_update_plan_tool,
)
from storage.blob_store import BlobStore


def create_live_autonomous_game_domain(
    *,
    scrcpy_client: ScrcpyClient,
    jev_client: JevDecisionClient,
    blob_store: BlobStore,
    profile: str | Path | GameProfile | None = None,
    tactical_policy: VisualSensor | None = None,
    sash_manager: SashMemoryManager | None = None,
    topology_memory: SemanticTopologyMemory | None = None,
    map_root_dir: str | Path | None = None,
    include_atomic_fallbacks: bool = True,
) -> DomainExtension:
    """
    Builds a zero-code-pluggable System Two Autonomous Game Domain driven entirely by `GameProfile`:
    - Four-layer memory (Working State + SASH Visual Milestones + Profile Semantic Topology + Episodic SQLite)
    - Persistent 2D Pose-Graph Spatial Map + OccupancyGrid + Semantic Landmark Index (`map_root_dir`)
    - Unified System One (`delegate_task` -> code-driven `TacticalController` + `VisualSensor` + `WaypointWalkController`)
    - Profile-driven scene observer (`observe_screen`), explicit checklist (`update_plan`), and direct UI tools (`tap_ui`, `atomic_swipe`, `atomic_wait`)
    """
    active_profile = load_game_profile(profile)
    sash = sash_manager or SashMemoryManager(max_upper_milestones=6, max_lower_frames=4)
    topo = topology_memory or SemanticTopologyMemory(profile=active_profile)
    resolved_map_dir = Path(map_root_dir) if map_root_dir is not None else None

    tools = [
        build_observe_screen_tool(
            scrcpy_client=scrcpy_client,
            jev_client=jev_client,
            blob_store=blob_store,
            sash_manager=sash,
            profile=active_profile,
            map_root_dir=resolved_map_dir,
        ),
        build_update_plan_tool(
            sash_manager=sash,
            profile=active_profile,
            map_root_dir=resolved_map_dir,
        ),
        build_delegate_task_tool(
            scrcpy_client=scrcpy_client,
            jev_client=jev_client,
            policy=tactical_policy,
            blob_store=blob_store,
            sash_manager=sash,
            profile=active_profile,
            map_root_dir=resolved_map_dir,
        ),
    ]
    if include_atomic_fallbacks:
        tools.extend(
            build_atomic_fallback_tools(
                scrcpy_client=scrcpy_client,
                blob_store=blob_store,
                sash_manager=sash,
                jev_client=jev_client,
                profile=active_profile,
                map_root_dir=resolved_map_dir,
            )
        )

    instructions = build_system_two_prompt(
        game_name=active_profile.game_name,
        scene_names=active_profile.scene_names_summary(),
        extra_instructions=active_profile.extra_system_instructions,
    )

    return DomainExtension(
        name=active_profile.domain_name,
        instructions=instructions,
        static_rules="",
        tools=tools,
        context_transforms=[
            SashContextTransform(
                sash_manager=sash,
                topology_lookup=topo.lookup_for_scene,
            )
        ],
        permission_rules=[game_high_risk_permission_rule],
        metadata={
            "game_id": active_profile.game_id,
            "game_name": active_profile.game_name,
            "sash_upper_cap": sash.max_upper_milestones,
            "sash_lower_cap": sash.max_lower_frames,
            "include_atomic_fallbacks": include_atomic_fallbacks,
        },
    )
