from __future__ import annotations

from pathlib import Path

from models.base import Message, ToolCallRequest
from models.llm.anthropic_adapter import AnthropicMessagesAdapter, _normalize_model_slug


def test_normalize_model_slug() -> None:
    assert _normalize_model_slug("Gemini 4 Neon") == "gemini-4-neon"
    assert _normalize_model_slug("gemini-3.8-flash") == "gemini-3.8-flash"


def test_anthropic_payload_builds_multimodal_tool_results_and_cache(tmp_path: Path) -> None:
    blob_dir = tmp_path / "blobs"
    blob_dir.mkdir()
    img = blob_dir / "abc123.jpg"
    img.write_bytes(b"\xff\xd8\xff\xe0fakejpg")

    adapter = AnthropicMessagesAdapter(
        model="Gemini 4 Neon",
        api_key="test-key",
        base_url="https://example.com/anthropic",
        blob_root=blob_dir,
    )
    assert adapter.name == "gemini-4-neon"
    assert adapter._endpoint == "https://example.com/anthropic/v1/messages"

    msgs = [
        Message.system("Static system prompt", cache=True),
        Message.user("Enter clinic and collect coins"),
        Message.assistant(
            "Observing first.",
            tool_calls=[ToolCallRequest(id="tc_1", name="observe_screen", arguments={"reason": "init"})],
        ),
        Message.tool_result(
            tool_call_id="tc_1",
            tool_name="observe_screen",
            text="Observed clinic",
            image_refs=["blobs/abc123.jpg"],
        ),
    ]
    tools = [
        {
            "name": "observe_screen",
            "description": "Observe live screen",
            "parameters": {"type": "object", "properties": {"reason": {"type": "string"}}},
        }
    ]
    payload = adapter._to_anthropic_payload(msgs, tools)
    assert payload["model"] == "gemini-4-neon"
    assert payload["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert payload["tools"][0]["input_schema"]["type"] == "object"
    # Verify tool_result message contains both text and base64 image/jpeg block
    tr_turn = payload["messages"][-1]
    assert tr_turn["role"] == "user"
    tr_block = tr_turn["content"][0]
    assert tr_block["type"] == "tool_result"
    assert tr_block["tool_use_id"] == "tc_1"
    img_blocks = [c for c in tr_block["content"] if c["type"] == "image"]
    assert len(img_blocks) == 1
    assert img_blocks[0]["source"]["media_type"] == "image/jpeg"
