from __future__ import annotations

from enum import Enum
from typing import Any


class ToolErrorKind(str, Enum):
    """Three-class error taxonomy from Section 04."""

    VALIDATION = "validation"      # Bad parameters -> returned to model for self-repair
    TRANSIENT = "transient"        # Network / ADB jitter / loading timeout -> runtime backoff retry
    FATAL = "fatal"                # Unrecoverable or permission denied -> abort / escalate


class ToolExecutionError(RuntimeError):
    def __init__(
        self,
        kind: ToolErrorKind,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.details = dict(details or {})


class ToolValidationError(ToolExecutionError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(ToolErrorKind.VALIDATION, message, details=details)


class ToolTransientError(ToolExecutionError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(ToolErrorKind.TRANSIENT, message, details=details)


class ToolFatalError(ToolExecutionError):
    def __init__(self, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(ToolErrorKind.FATAL, message, details=details)


class ToolPermissionDeniedError(ToolExecutionError):
    def __init__(self, message: str, *, rule_name: str = "policy", details: dict[str, Any] | None = None) -> None:
        merged = dict(details or {})
        merged["rule_name"] = rule_name
        super().__init__(ToolErrorKind.FATAL, message, details=merged)
        self.rule_name = rule_name
