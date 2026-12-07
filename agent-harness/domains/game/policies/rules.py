from __future__ import annotations

from typing import Any

from core.session import Session
from models.base import ContentPart, Message
from tools.permissions import PermissionDecision
from tools.schema import ToolSpec

HIGH_RISK_KEYWORDS = (
    "充值",
    "recharge",
    "购买钻石",
    "648",
    "分解",
    "dismantle",
    "消耗稀有钻石",
    "spend 500 gems",
)

HIGH_RISK_TAGS = {"recharge", "dismantle", "rare_currency"}


def game_high_risk_permission_rule(
    tool: ToolSpec,
    arguments: dict[str, Any],
    session_state: dict[str, Any],
) -> PermissionDecision | None:
    """
    Intercepts high-risk game operations (recharge, rare currency spending, gear dismantling)
    using either target_id/label arguments or the latest Observation bounding boxes.
    """
    if tool.name not in (
        "click",
        "tap_ui",
        "atomic_tap",
        "run_visual_controller",
        "delegate_task",
    ):
        return None

    # Check explicit target label / objective strings
    for key in ("target_id", "objective", "instructions", "goal", "target_description", "reason"):
        val = str(arguments.get(key, "")).lower()
        for kw in HIGH_RISK_KEYWORDS:
            if kw in val:
                return PermissionDecision(
                    decision="confirm",
                    reason=f"High-risk game keyword '{kw}' detected in {tool.name}.{key}",
                    rule_name="game_high_risk_keyword_guard",
                )

    # Check coordinates / target_id against latest observation candidates (only for click)
    last_obs = session_state.get("last_observation")
    if tool.name == "click" and last_obs is not None:
        cand = None
        target_id = arguments.get("target_id")
        if target_id:
            cand = last_obs.find_candidate(str(target_id))
        elif "x" in arguments and "y" in arguments and arguments["x"] is not None and arguments["y"] is not None:
            cand = last_obs.find_at_point(int(arguments["x"]), int(arguments["y"]))

        if cand is not None:
            if cand.risk_tag in HIGH_RISK_TAGS:
                return PermissionDecision(
                    decision="deny",
                    reason=f"Blocked high-risk UI element '{cand.id}' ({cand.label}) [risk={cand.risk_tag}]",
                    rule_name="game_high_risk_ui_guard",
                )
            lower_label = cand.label.lower()
            for kw in HIGH_RISK_KEYWORDS:
                if kw in lower_label:
                    return PermissionDecision(
                        decision="deny",
                        reason=f"Blocked high-risk UI label '{cand.label}' matching '{kw}'",
                        rule_name="game_high_risk_ui_guard",
                    )

    return None


class GameVisualWindowTransform:
    """
    Domain-specific ContextTransform:
    - Isolates verbose SubLoop intermediate output if any leaks into tool text
    - Ensures latest screen state metadata is cleanly visible at the tail of context
    """

    def __init__(self, *, max_tool_text_chars: int = 1200) -> None:
        self.max_tool_text_chars = max_tool_text_chars

    def apply(self, messages: list[Message], session: Session) -> list[Message]:
        out: list[Message] = []
        for msg in messages:
            if msg.role == "tool" and len(msg.text) > self.max_tool_text_chars:
                cloned = msg.model_copy(deep=True)
                truncated = cloned.text[: self.max_tool_text_chars] + "\n...[truncated by GameVisualWindowTransform]"
                new_parts = [ContentPart.from_text(truncated)]
                new_parts.extend(p for p in cloned.parts if p.type != "text")
                cloned.parts = new_parts
                out.append(cloned)
            else:
                out.append(msg)
        return out
