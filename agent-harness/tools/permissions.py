from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from tools.schema import ToolSpec

PermissionDecisionKind = Literal["allow", "deny", "confirm"]


@dataclass
class PermissionDecision:
    decision: PermissionDecisionKind
    reason: str = ""
    rule_name: str = ""


PermissionRuleFn = Callable[[ToolSpec, dict[str, Any], dict[str, Any]], PermissionDecision | None]
ConfirmationCallback = Callable[[ToolSpec, dict[str, Any], str], bool]


class PermissionPolicy:
    """Pre-execution guardrail framework shared across Game, Coding, and Browser domains."""

    def __init__(
        self,
        rules: list[PermissionRuleFn] | None = None,
        *,
        confirm_callback: ConfirmationCallback | None = None,
    ) -> None:
        self._rules: list[PermissionRuleFn] = list(rules or [])
        self._confirm_callback = confirm_callback

    def add_rule(self, rule: PermissionRuleFn) -> None:
        self._rules.append(rule)

    def evaluate(
        self,
        tool: ToolSpec,
        arguments: dict[str, Any],
        session_state: dict[str, Any] | None = None,
    ) -> PermissionDecision:
        state = session_state or {}
        for rule in self._rules:
            decision = rule(tool, arguments, state)
            if decision is None:
                continue
            if decision.decision == "confirm":
                if self._confirm_callback is not None and self._confirm_callback(
                    tool, arguments, decision.reason
                ):
                    return PermissionDecision(
                        decision="allow",
                        reason=f"Confirmed by operator: {decision.reason}",
                        rule_name=decision.rule_name,
                    )
                return PermissionDecision(
                    decision="deny",
                    reason=f"Requires human confirmation ({decision.reason})",
                    rule_name=decision.rule_name,
                )
            return decision
        return PermissionDecision(decision="allow")
