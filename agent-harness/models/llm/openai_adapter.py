from __future__ import annotations

import base64
import json
import os
import time
from pathlib import Path
from typing import Any

from core.budget import TokenUsage
from models.base import Message, ModelAdapter, ModelResponse, ToolCallRequest


class OpenAIModelAdapter(ModelAdapter):
    """Official OpenAI SDK multimodal adapter with tool calling & image blob resolution."""

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        blob_root: Path | None = None,
    ) -> None:
        self.name = model
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._blob_root = blob_root
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from openai import AsyncOpenAI
            except ImportError as exc:
                raise RuntimeError(
                    "OpenAI SDK not installed. Run `uv pip install openai`."
                ) from exc
            self._client = AsyncOpenAI(api_key=self._api_key, base_url=self._base_url)
        return self._client

    def _encode_image(self, ref: str, mime_type: str) -> str:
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
        return f"data:{effective_mime};base64,{data}"

    def _to_openai_messages(self, messages: list[Message]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                result.append(
                    {
                        "role": "tool",
                        "tool_call_id": msg.tool_call_id or "call_0",
                        "content": msg.text,
                    }
                )
                # OpenAI tool role only supports text; attach images in a follow-up user turn
                if msg.image_refs:
                    content_parts: list[dict[str, Any]] = [
                        {"type": "text", "text": f"[Visual observation from tool {msg.tool_name}]"}
                    ]
                    for part in msg.parts:
                        if part.type == "image_ref" and part.image_ref:
                            content_parts.append(
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": self._encode_image(part.image_ref, part.mime_type)
                                    },
                                }
                            )
                    result.append({"role": "user", "content": content_parts})
                continue

            if msg.role == "assistant" and msg.tool_calls:
                result.append(
                    {
                        "role": "assistant",
                        "content": msg.text or None,
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                                },
                            }
                            for tc in msg.tool_calls
                        ],
                    }
                )
                continue

            if any(p.type in ("image_ref", "image_base64") for p in msg.parts):
                content: list[dict[str, Any]] = []
                for part in msg.parts:
                    if part.type == "text" and part.text is not None:
                        content.append({"type": "text", "text": part.text})
                    elif part.type == "image_ref" and part.image_ref:
                        content.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": self._encode_image(part.image_ref, part.mime_type)
                                },
                            }
                        )
                    elif part.type == "image_base64" and part.image_base64:
                        content.append(
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:{part.mime_type};base64,{part.image_base64}"
                                },
                            }
                        )
                result.append({"role": msg.role, "content": content})
            else:
                result.append({"role": msg.role, "content": msg.text})
        return result

    async def generate(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        *,
        span_id: str | None = None,
    ) -> ModelResponse:
        client = self._get_client()
        t0 = time.monotonic()
        kwargs: dict[str, Any] = {
            "model": self.name,
            "messages": self._to_openai_messages(messages),
        }
        if tools:
            kwargs["tools"] = [
                {"type": "function", "function": schema} for schema in tools
            ]
        completion = await client.chat.completions.create(**kwargs)
        latency_ms = int((time.monotonic() - t0) * 1000)

        choice = completion.choices[0].message
        tool_calls: list[ToolCallRequest] = []
        for tc in choice.tool_calls or []:
            args = json.loads(tc.function.arguments or "{}")
            tool_calls.append(ToolCallRequest(id=tc.id, name=tc.function.name, arguments=args))

        usage_obj = completion.usage
        in_tok = getattr(usage_obj, "prompt_tokens", 0) or 0
        out_tok = getattr(usage_obj, "completion_tokens", 0) or 0
        details = getattr(usage_obj, "prompt_tokens_details", None)
        cached_tok = getattr(details, "cached_tokens", 0) or 0 if details else 0

        return ModelResponse(
            model_name=self.name,
            text=choice.content or "",
            tool_calls=tool_calls,
            usage=TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                cached_input_tokens=cached_tok,
                cost_usd=0.0,
            ),
            latency_ms=latency_ms,
        )
