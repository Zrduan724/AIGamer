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


def test_anthropic_adapter_parses_thinking_text_and_tool_calls() -> None:
    import asyncio

    adapter = AnthropicMessagesAdapter(
        model="gemini-3.8-flash",
        api_key="test-key",
        base_url="https://example.com/anthropic",
    )
    adapter._post_sync = lambda payload: {  # type: ignore[method-assign]
        "model": "gemini-3.8-flash",
        "stop_reason": "tool_use",
        "content": [
            {"type": "thinking", "thinking": "Coin pile is at (0.62, 0.44), doorway is clear."},
            {"type": "text", "text": "看到走廊右侧有一堆铜币，直接直线走过去收取。"},
            {
                "type": "tool_use",
                "id": "call_99",
                "name": "delegate_task",
                "input": {
                    "objective": "Collect floor copper coins",
                    "target_description": "brown copper coin stack",
                    "completion_criteria": "No visible copper coins remain",
                    "waypoints": [[0.62, 0.44]],
                },
            },
        ],
        "usage": {"input_tokens": 500, "output_tokens": 120, "cache_read_input_tokens": 300},
    }

    resp = asyncio.run(adapter.generate([Message.user("Collect coins")]))
    assert resp.thinking == "Coin pile is at (0.62, 0.44), doorway is clear."
    assert "走廊右侧有一堆铜币" in resp.text
    assert resp.stop_reason == "tool_use"
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].arguments["waypoints"] == [[0.62, 0.44]]


def test_anthropic_payload_downgrades_orphaned_tool_result_after_compaction() -> None:
    """An orphaned tool_result without a preceding matching tool_use must be serialized as plain user text."""
    adapter = AnthropicMessagesAdapter(
        model="gemini-3.8-flash",
        api_key="test-key",
        base_url="https://example.com/anthropic",
    )
    msgs = [
        Message.system("System"),
        Message.user("Play for 10 minutes"),
        Message.tool_result(
            tool_call_id="compacted_tc_7",
            tool_name="delegate_task",
            text="Earlier result whose tool_use was compacted",
        ),
    ]
    payload = adapter._to_anthropic_payload(msgs, None)
    all_blocks = [b for m in payload["messages"] for b in m["content"]]
    assert not any(b.get("type") == "tool_result" for b in all_blocks)
    assert any("Earlier result" in b.get("text", "") for b in all_blocks)
