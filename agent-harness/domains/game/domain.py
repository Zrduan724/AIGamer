from __future__ import annotations

from core.domain import DomainExtension
from domains.game.controller.decision_model import DecisionModel, HeuristicFastDecisionModel
from domains.game.controller.jev_client import JevDecisionClient
from domains.game.controller.verifier import TwoTierVerifier
from domains.game.env.android import GameEnvironment
from domains.game.env.scrcpy_driver import ScrcpyClient
from domains.game.instructions.prompts import GAME_STATIC_RULES, GAME_SYSTEM_PROMPT
from domains.game.perception.grounding import PerceptionPipeline
from domains.game.policies.rules import GameVisualWindowTransform, game_high_risk_permission_rule
from domains.game.tools.atomic import build_atomic_game_tools
from domains.game.tools.controller_tools import (
    build_gui_controller_tool,
    build_navigation_controller_tool,
)
from domains.game.tools.visual_controller_tool import build_visual_controller_tool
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
        tools.append(build_gui_controller_tool(scrcpy_client=scrcpy_client, jev_client=jev_client))
        tools.append(
            build_navigation_controller_tool(scrcpy_client=scrcpy_client, jev_client=jev_client)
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
            "live_dual_controllers": scrcpy_client is not None and jev_client is not None,
        },
    )
