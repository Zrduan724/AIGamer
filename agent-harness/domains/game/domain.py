from __future__ import annotations

from pathlib import Path

from core.domain import DomainExtension
from domains.game.controller.decision_model import DecisionModel, HeuristicFastDecisionModel
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.tactical_policy import TacticalPolicy
from domains.game.controller.verifier import TwoTierVerifier
from domains.game.env.android import GameEnvironment
from domains.game.env.scrcpy_driver import ScrcpyClient
from domains.game.instructions.prompts import (
    GAME_STATIC_RULES,
    GAME_SYSTEM_PROMPT,
    build_system_two_prompt,
)
from domains.game.memory.sash_memory import SashContextTransform, SashMemoryManager
from domains.game.memory.topology_memory import SemanticTopologyMemory
from domains.game.perception.grounding import PerceptionPipeline
from domains.game.policies.rules import GameVisualWindowTransform, game_high_risk_permission_rule
from domains.game.profile import GameProfile, load_game_profile
from domains.game.tools.atomic import build_atomic_game_tools
from domains.game.tools.controller_tools import (
    build_atomic_fallback_tools,
    build_delegate_task_tool,
    build_observe_screen_tool,
    build_update_plan_tool,
)
from domains.game.tools.visual_controller_tool import build_visual_controller_tool
from storage.blob_store import BlobStore
from storage.session_store import SessionStore


def create_game_domain(
    *,
    env: GameEnvironment,
    perception: PerceptionPipeline,
    decision_model: DecisionModel | None = None,
    verifier: TwoTierVerifier | None = None,
    session_store: SessionStore | None = None,
    include_visual_controller: bool = True,
    scrcpy_client: ScrcpyClient | None = None,
    jev_client: JevDecisionClient | None = None,
    tactical_policy: TacticalPolicy | None = None,
) -> DomainExtension:
    """Builds the complete Game Domain extension without leaking game specifics into Agent Core."""
    tools = build_atomic_game_tools(env, perception)
    if include_visual_controller:
        tools.append(
            build_visual_controller_tool(
                env=env,
                perception=perception,
                decision_model=decision_model or HeuristicFastDecisionModel(),
                verifier=verifier or TwoTierVerifier(),
                session_store=session_store,
            )
        )
    if scrcpy_client is not None and jev_client is not None:
        tools.append(
            build_delegate_task_tool(
                scrcpy_client=scrcpy_client,
                jev_client=jev_client,
                policy=tactical_policy,
            )
        )
    return DomainExtension(
        name="game",
        instructions=GAME_SYSTEM_PROMPT,
        static_rules=GAME_STATIC_RULES,
        tools=tools,
        context_transforms=[GameVisualWindowTransform()],
        permission_rules=[game_high_risk_permission_rule],
        metadata={
            "include_visual_controller": include_visual_controller,
            "live_tactical_controller": scrcpy_client is not None and jev_client is not None,
        },
    )


def create_live_autonomous_game_domain(
    *,
    scrcpy_client: ScrcpyClient,
    jev_client: JevDecisionClient,
    blob_store: BlobStore,
    profile: str | Path | GameProfile | None = None,
    tactical_policy: TacticalPolicy | None = None,
    sash_manager: SashMemoryManager | None = None,
    topology_memory: SemanticTopologyMemory | None = None,
    include_atomic_fallbacks: bool = True,
) -> DomainExtension:
    """
    Builds a zero-code-pluggable System Two Autonomous Game Domain driven entirely by `GameProfile`:
    - Four-layer memory (Working State + SASH Visual Milestones + Profile Semantic Topology + Episodic SQLite)
    - Unified two-layer System One (`delegate_task` -> S1-A `TacticalPolicy` + S1-B `WaypointWalkController`)
    - Profile-driven scene observer (`observe_screen`), explicit checklist (`update_plan`), and atomic fallbacks
    """
    active_profile = load_game_profile(profile)
    sash = sash_manager or SashMemoryManager(max_upper_milestones=3, max_lower_frames=2)
    topo = topology_memory or SemanticTopologyMemory(profile=active_profile)

    tools = [
        build_observe_screen_tool(
            scrcpy_client=scrcpy_client,
            jev_client=jev_client,
            blob_store=blob_store,
            sash_manager=sash,
            profile=active_profile,
        ),
        build_update_plan_tool(sash_manager=sash),
        build_delegate_task_tool(
            scrcpy_client=scrcpy_client,
            jev_client=jev_client,
            policy=tactical_policy,
            blob_store=blob_store,
            sash_manager=sash,
            profile=active_profile,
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
