from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Callable


class CancelledError(RuntimeError):
    """Raised when a CancellationToken is triggered."""

    def __init__(self, reason: str = "cancelled") -> None:
        super().__init__(f"Operation cancelled: {reason}")
        self.reason = reason


class BudgetExceededError(RuntimeError):
    """Raised when step, wall-clock, token, or cost budget is exhausted."""

    def __init__(self, dimension: str, current: float | int, limit: float | int) -> None:
        super().__init__(f"Budget exceeded on {dimension}: {current} > {limit}")
        self.dimension = dimension
        self.current = current
        self.limit = limit


class CancellationToken:
    """Hierarchical cancellation token that propagates from outer loop to subloops."""

    def __init__(self, parent: CancellationToken | None = None) -> None:
        self._cancelled = False
        self._reason: str | None = None
        self._event = asyncio.Event()
        self._callbacks: list[Callable[[str], None]] = []
        self._children: list[CancellationToken] = []
        if parent is not None:
            parent._register_child(self)
            if parent.is_cancelled:
                self.cancel(parent.reason or "parent_cancelled")

    def _register_child(self, child: CancellationToken) -> None:
        self._children.append(child)

    def child(self) -> CancellationToken:
        return CancellationToken(parent=self)

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled

    @property
    def reason(self) -> str | None:
        return self._reason

    def cancel(self, reason: str = "user_requested") -> None:
        if self._cancelled:
            return
        self._cancelled = True
        self._reason = reason
        self._event.set()
        for cb in list(self._callbacks):
            cb(reason)
        for child in list(self._children):
            child.cancel(reason)

    def on_cancel(self, callback: Callable[[str], None]) -> None:
        if self._cancelled:
            callback(self._reason or "cancelled")
        else:
            self._callbacks.append(callback)

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise CancelledError(self._reason or "cancelled")

    async def wait_cancelled(self) -> str:
        await self._event.wait()
        return self._reason or "cancelled"


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(self, other: TokenUsage) -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.cached_input_tokens += other.cached_input_tokens
        self.cost_usd += other.cost_usd


@dataclass
class Budget:
    """Tracks step count, wall-clock duration, token count, and USD cost.

    Capability-testing posture: only the wall-clock timeout is a real constraint.
    Step / token / cost dimensions are effectively unbounded so a long autonomous run is
    never cut short by bookkeeping limits.
    """

    max_steps: int = 1_000_000
    max_wall_seconds: float = 600.0
    max_tokens: int = 10_000_000_000
    max_cost_usd: float = 1_000_000.0
    steps_used: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    started_monotonic: float = field(default_factory=time.monotonic)

    @property
    def elapsed_seconds(self) -> float:
        return time.monotonic() - self.started_monotonic

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.max_wall_seconds - self.elapsed_seconds)

    def check_step_and_cost(self) -> None:
        if self.steps_used >= self.max_steps:
            raise BudgetExceededError("steps", self.steps_used, self.max_steps)
        elapsed = self.elapsed_seconds
        if elapsed > self.max_wall_seconds:
            raise BudgetExceededError("wall_seconds", round(elapsed, 3), self.max_wall_seconds)
        if self.usage.total_tokens > self.max_tokens:
            raise BudgetExceededError("tokens", self.usage.total_tokens, self.max_tokens)
        if self.usage.cost_usd > self.max_cost_usd:
            raise BudgetExceededError("cost_usd", round(self.usage.cost_usd, 6), self.max_cost_usd)

    def consume_step(self) -> int:
        self.steps_used += 1
        return self.steps_used

    def record(self, usage: TokenUsage | None) -> None:
        if usage is None:
            return
        self.usage.add(usage)

    def child_budget(
        self,
        max_steps: int,
        max_wall_seconds: float,
        max_tokens: int | None = None,
        max_cost_usd: float | None = None,
    ) -> Budget:
        remaining_tokens = max(0, self.max_tokens - self.usage.total_tokens)
        remaining_cost = max(0.0, self.max_cost_usd - self.usage.cost_usd)
        return Budget(
            max_steps=max_steps,
            max_wall_seconds=min(max_wall_seconds, self.remaining_seconds),
            max_tokens=min(max_tokens, remaining_tokens) if max_tokens is not None else remaining_tokens,
            max_cost_usd=min(max_cost_usd, remaining_cost) if max_cost_usd is not None else remaining_cost,
        )

    def summary(self) -> dict[str, float | int]:
        # Anthropic/compatible gateways report uncached `input_tokens` separately from `cached_input_tokens`
        total_prompt_tokens = self.usage.input_tokens + self.usage.cached_input_tokens
        cache_hit_ratio = (
            self.usage.cached_input_tokens / total_prompt_tokens
            if total_prompt_tokens > 0
            else 0.0
        )
        return {
            "steps_used": self.steps_used,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "input_tokens": self.usage.input_tokens,
            "output_tokens": self.usage.output_tokens,
            "cached_input_tokens": self.usage.cached_input_tokens,
            "cache_hit_ratio": round(cache_hit_ratio, 4),
            "cost_usd": round(self.usage.cost_usd, 6),
        }
