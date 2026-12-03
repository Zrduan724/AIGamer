from __future__ import annotations

import asyncio
import hashlib
import time
from typing import Any, Callable, Sequence

from core.budget import TokenUsage
from models.base import Message, ModelAdapter, ModelResponse, ToolCallRequest


def estimate_message_tokens(messages: list[Message]) -> tuple[int, int]:
    """Estimate (total_input_tokens, cached_prefix_tokens) deterministically."""
    total = 0
    cached = 0
    for msg in messages:
        msg_tokens = max(4, len(msg.text) // 4)
        for part in msg.parts:
            if part.type in ("image_ref", "image_base64"):
                msg_tokens += 256  # Representative multimodal image tile cost
        for call in msg.tool_calls:
            msg_tokens += max(8, len(str(call.arguments)) // 4)
        total += msg_tokens
        if msg.cache_control == "ephemeral":
            cached += msg_tokens
    return total, cached


class ScriptedModelAdapter(ModelAdapter):
    """Deterministic programmable multimodal adapter for tests, demos, and offline baselines."""

    def __init__(
        self,
        handler: Callable[[list[Message], list[dict[str, Any]] | None, int], ModelResponse]
        | Sequence[ModelResponse],
        *,
        name: str = "scripted-system-two",
        simulated_latency_ms: int = 10,
        cost_per_1k_input: float = 0.003,
        cost_per_1k_cached: float = 0.0003,
        cost_per_1k_output: float = 0.015,
    ) -> None:
        self.name = name
        self._handler = handler
        self._simulated_latency_ms = simulated_latency_ms
        self._cost_in = cost_per_1k_input
        self._cost_cached = cost_per_1k_cached
        self._cost_out = cost_per_1k_output
        self.call_count = 0
        self._seen_prefix_hashes: set[str] = set()
        self.recorded_calls: list[dict[str, Any]] = []

    def _prefix_hash(self, messages: list[Message]) -> str:
        prefix = [m.text for m in messages if m.cache_control == "ephemeral"]
        return hashlib.sha256("\n---\n".join(prefix).encode("utf-8")).hexdigest()[:16]

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        span_id: str | None = None,
    ) -> ModelResponse:
        t0 = time.monotonic()
        if self._simulated_latency_ms > 0:
            await asyncio.sleep(self._simulated_latency_ms / 1000.0)

        idx = self.call_count
        self.call_count += 1

        if callable(self._handler):
            resp = self._handler(messages, tools, idx)
        else:
            if idx < len(self._handler):
                resp = self._handler[idx].model_copy(deep=True)
            else:
                resp = ModelResponse(model_name=self.name, text="Task completed.")

        total_in, cacheable_in = estimate_message_tokens(messages)
        prefix_hash = self._prefix_hash(messages)
        cache_hit = prefix_hash in self._seen_prefix_hashes and cacheable_in > 0
        self._seen_prefix_hashes.add(prefix_hash)
        cached_in = cacheable_in if cache_hit else 0
        uncached_in = max(0, total_in - cached_in)
        out_tokens = max(8, len(resp.text) // 4 + sum(20 for _ in resp.tool_calls))

        cost = (
            uncached_in / 1000.0 * self._cost_in
            + cached_in / 1000.0 * self._cost_cached
            + out_tokens / 1000.0 * self._cost_out
        )
        if resp.usage.total_tokens == 0:
            resp.usage = TokenUsage(
                input_tokens=total_in,
                output_tokens=out_tokens,
                cached_input_tokens=cached_in,
                cost_usd=round(cost, 6),
            )
        resp.model_name = resp.model_name or self.name
        resp.latency_ms = max(1, int((time.monotonic() - t0) * 1000))

        self.recorded_calls.append(
            {
                "call_index": idx,
                "span_id": span_id,
                "message_count": len(messages),
                "image_count": sum(len(m.image_refs) for m in messages),
                "input_tokens": resp.usage.input_tokens,
                "cached_input_tokens": resp.usage.cached_input_tokens,
                "cache_hit": cache_hit,
                "tool_calls": [c.name for c in resp.tool_calls],
            }
        )
        return resp


def make_tool_call(call_id: str, name: str, **kwargs: Any) -> ToolCallRequest:
    return ToolCallRequest(id=call_id, name=name, arguments=kwargs)
