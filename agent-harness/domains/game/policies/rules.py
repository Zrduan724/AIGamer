from __future__ import annotations

from typing import Any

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


def game_high_risk_permission_rule(
    tool: ToolSpec,
    arguments: dict[str, Any],
    session_state: dict[str, Any],
) -> PermissionDecision | None:
    """
    Intercepts high-risk game operations (recharge, rare currency spending, gear dismantling)
    across System Two tools (`tap_ui`, `delegate_task`).
    """
    if tool.name not in ("tap_ui", "delegate_task"):
        return None

    for key in ("objective", "target_description", "completion_criteria", "hint", "reason"):
        val = str(arguments.get(key, "")).lower()
        for kw in HIGH_RISK_KEYWORDS:
            if kw in val:
                return PermissionDecision(
                    decision="confirm",
                    reason=f"High-risk game keyword '{kw}' detected in {tool.name}.{key}",
                    rule_name="game_high_risk_keyword_guard",
                )

    return None
