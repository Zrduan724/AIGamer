from __future__ import annotations

import asyncio
import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from core.budget import TokenUsage
from models.base import Message, ModelAdapter, ModelResponse, ToolCallRequest


def _normalize_model_slug(name: str) -> str:
    """Normalize display names like 'Gemini 4 Neon' into standard lowercase hyphen slugs."""
    cleaned = name.strip()
    if " " in cleaned:
        return "-".join(cleaned.lower().split())
    return cleaned


class AnthropicMessagesAdapter(ModelAdapter):
    """
    Zero-dependency Anthropic Messages API (`/v1/messages`) multimodal adapter.

    Supports:
    - System prompt blocks with `cache_control: {"type": "ephemeral"}`
    - Multimodal base64 image blocks inside user and tool_result turns
    - Native tool calling (`tools` / `tool_use` / `tool_result`)
    - Anthropic-compatible gateways (including Gemini 4 Neon via Anthropic bridge)
    """

    def __init__(
        self,
        model: str = "deepseek-v4-flash",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        blob_root: Path | None = None,
        max_tokens: int = 4096,
        thinking_budget_tokens: int | None = 192,
        timeout_s: float = 120.0,
    ) -> None:
        self.name = _normalize_model_slug(model)
        self._api_key = (
            api_key
            or os.environ.get("SYSTEM2_API_KEY")
            or os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")
        )
        raw_base = (
            base_url
            or os.environ.get("SYSTEM2_BASE_URL")
            or os.environ.get("ANTHROPIC_BASE_URL")
            or "https://api.anthropic.com"
        ).rstrip("/")
        self._endpoint = raw_base if raw_base.endswith("/v1/messages") else f"{raw_base}/v1/messages"
        self._blob_root = blob_root
        self._max_tokens = max_tokens
        self._thinking_budget_tokens = thinking_budget_tokens
        self._timeout_s = timeout_s

    def _resolve_image_block(self, ref: str, mime_type: str) -> dict[str, Any]:
        path = Path(ref)
        if not path.is_absolute() and self._blob_root is not None:
            clean = ref.replace("\\", "/")
            if clean.startswith("blobs/"):
                candidate = self._blob_root / clean[len("blobs/") :]
            else:
                candidate = self._blob_root / clean
            if candidate.exists():
                path = candidate
        ext = path.suffix.lower()
        effective_mime = "image/jpeg" if ext in (".jpg", ".jpeg") else mime_type
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        return {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": effective_mime,
                "data": data,
            },
        }

    def _to_anthropic_payload(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        system_blocks: list[dict[str, Any]] = []
        conv: list[dict[str, Any]] = []
        seen_tool_use_ids: set[str] = set()

        def _append_msg(role: str, blocks: list[dict[str, Any]]) -> None:
            if not blocks:
                return
            # Anthropic requires strictly alternating user/assistant turns; merge consecutive same-role turns
            if conv and conv[-1]["role"] == role:
                conv[-1]["content"].extend(blocks)
            else:
                conv.append({"role": role, "content": list(blocks)})

        for msg in messages:
            if msg.role == "system":
                txt = msg.text.strip()
                if txt:
                    blk: dict[str, Any] = {"type": "text", "text": txt}
                    if msg.cache_control == "ephemeral":
                        blk["cache_control"] = {"type": "ephemeral"}
                    system_blocks.append(blk)
                continue

            if msg.role == "tool":
                # Anthropic/Gemini bridges reject orphaned tool_result blocks whose tool_use was compacted away.
                tr_content: list[dict[str, Any]] = []
                if msg.text:
                    tr_content.append({"type": "text", "text": msg.text})
                for part in msg.parts:
                    if part.type == "image_ref" and part.image_ref:
                        tr_content.append(self._resolve_image_block(part.image_ref, part.mime_type))
                    elif part.type == "image_base64" and part.image_base64:
                        tr_content.append(
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": part.mime_type,
                                    "data": part.image_base64,
                                },
                            }
                        )
                tc_id = msg.tool_call_id or "call_0"
                if tc_id in seen_tool_use_ids:
                    _append_msg(
                        "user",
                        [
                            {
                                "type": "tool_result",
                                "tool_use_id": tc_id,
                                "content": tr_content or [{"type": "text", "text": "(empty)"}],
                            }
                        ],
                    )
                else:
                    fallback_blocks: list[dict[str, Any]] = [
                        {"type": "text", "text": f"[Historical tool output ({msg.tool_name or tc_id})]"}
                    ] + tr_content
                    _append_msg("user", fallback_blocks)
                continue

            if msg.role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.text:
                    blocks.append({"type": "text", "text": msg.text})
                for tc in msg.tool_calls:
                    seen_tool_use_ids.add(tc.id)
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments,
                        }
                    )
                _append_msg("assistant", blocks)
                continue

            # user turn
            u_blocks: list[dict[str, Any]] = []
            for part in msg.parts:
                if part.type == "text" and part.text is not None:
                    u_blocks.append({"type": "text", "text": part.text})
                elif part.type == "image_ref" and part.image_ref:
                    u_blocks.append(self._resolve_image_block(part.image_ref, part.mime_type))
                elif part.type == "image_base64" and part.image_base64:
                    u_blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": part.mime_type,
                                "data": part.image_base64,
                            },
                        }
                    )
            # Mark SASH Upper Sash milestone block with ephemeral cache breakpoint
            if u_blocks and msg.metadata.get("sash") == "upper":
                u_blocks[-1]["cache_control"] = {"type": "ephemeral"}
            _append_msg("user", u_blocks)

        # Place an additional ephemeral prefix cache breakpoint right before the trailing dynamic
        # WorkingState block (`sash == "working_tail"`) so all append-only stage history hits cache!
        if len(conv) >= 2 and messages and messages[-1].metadata.get("sash") == "working_tail":
            penultimate = conv[-2].get("content")
            if isinstance(penultimate, list) and penultimate:
                penultimate[-1]["cache_control"] = {"type": "ephemeral"}

        payload: dict[str, Any] = {
            "model": self.name,
            "max_tokens": self._max_tokens,
            "messages": conv,
        }
        if self._thinking_budget_tokens is not None and self._thinking_budget_tokens > 0:
            payload["thinking"] = {
                "type": "enabled",
                "budget_tokens": self._thinking_budget_tokens,
            }
        if system_blocks:
            payload["system"] = system_blocks
        if tools:
            tool_defs = [
                {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "input_schema": t.get("parameters", {"type": "object", "properties": {}}),
                }
                for t in tools
            ]
            if tool_defs:
                tool_defs[-1]["cache_control"] = {"type": "ephemeral"}
            payload["tools"] = tool_defs
        return payload

    def _post_sync(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self._api_key:
            raise ValueError("Missing API key for AnthropicMessagesAdapter.")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self._endpoint,
            data=body,
            headers={
                "x-api-key": self._api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"Anthropic API HTTP {exc.code}: {err_body[:500]}") from exc

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        span_id: str | None = None,
    ) -> ModelResponse:
        _ = span_id
        payload = self._to_anthropic_payload(messages, tools)
        t0 = time.monotonic()
        raw = await asyncio.to_thread(self._post_sync, payload)
        latency_ms = max(1, int((time.monotonic() - t0) * 1000))

        text_parts: list[str] = []
        thinking_parts: list[str] = []
        tool_calls: list[ToolCallRequest] = []
        for blk in raw.get("content") or []:
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "thinking":
                thought = blk.get("thinking") or blk.get("text")
                if thought:
                    thinking_parts.append(str(thought))
            elif btype == "text" and blk.get("text"):
                text_parts.append(str(blk["text"]))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCallRequest(
                        id=str(blk.get("id") or f"tc_{len(tool_calls)}"),
                        name=str(blk.get("name") or ""),
                        arguments=dict(blk.get("input") or {}),
                    )
                )

        usage_raw = raw.get("usage") or {}
        in_tok = int(usage_raw.get("input_tokens") or 0)
        out_tok = int(usage_raw.get("output_tokens") or 0)
        cached_tok = int(usage_raw.get("cache_read_input_tokens") or 0)

        return ModelResponse(
            model_name=str(raw.get("model") or self.name),
            text="\n".join(text_parts),
            thinking="\n".join(thinking_parts),
            stop_reason=str(raw.get("stop_reason") or ""),
            tool_calls=tool_calls,
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
            ),
            latency_ms=latency_ms,
        )
