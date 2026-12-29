"""TUI / simple 共享主循环的图片工具集成测试。"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import main as main_module
from system.models import ModelConfig
from utils.conversations import ConversationStore
from utils.llm_client import AsyncBaseLLMClient
from utils.vision import resolve_image_attachment


class _Client:
    def __init__(self, responses):
        self._responses = responses

    @staticmethod
    def append_assistant_message(history, message):
        history.append(message)

    @staticmethod
    def format_tool_result(tool_id, tool_name, output):
        return AsyncBaseLLMClient.format_tool_result(
            None,
            tool_id,
            tool_name,
            output,
        )


def _tool_call(call_id: str, name: str, arguments: str) -> dict:
    return {"id": call_id, "name": name, "arguments": arguments}


def _responses(tool_call: dict, final_text: str):
    return [
        (
            "",
            [tool_call],
            {"role": "assistant", "content": None, "tool_calls": [tool_call]},
            False,
        ),
        (
            final_text,
            [],
            {"role": "assistant", "content": final_text},
            False,
        ),
    ]


def _run_main_loop(monkeypatch, tmp_path, *, client, responses, message_format):
    store = ConversationStore(tmp_path / "conversations")
    store.create()
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "look"},
    ]
    monkeypatch.setattr(
        "system.models.get_current_model_config",
        lambda: ModelConfig(
            "https://example.com",
            "key",
            "model",
            message_format=message_format,
        ),
    )
    with (
        patch.object(main_module, "CONVERSATION_STORE", store),
        patch.object(main_module, "compact_tool_outputs"),
        patch.object(main_module, "get_dynamic_system_prompt", return_value="system"),
        patch.object(main_module, "get_current_tools_definition", return_value=[]),
        patch.object(main_module, "_render_token_usage"),
        patch.object(
            main_module,
            "_stream_with_render",
            AsyncMock(side_effect=responses),
        ),
        patch.object(
            main_module.GLOBAL_MCP_MANAGER,
            "get_registry_snapshot",
            return_value=([], {}),
        ),
        patch.object(main_module, "refresh_token_usage"),
        patch.object(main_module, "estimate_tokens", return_value=0),
        patch.object(main_module, "_apply_pending_title"),
        patch.object(
            main_module,
            "_generate_title_if_missing",
            AsyncMock(return_value=False),
        ),
        patch.object(main_module, "post_tui") as post_tui,
        patch.object(main_module, "is_plan_mode", return_value=False),
        patch.object(main_module, "consume_temporary_query", return_value=None),
        patch.object(main_module, "clear_temporary_query"),
        patch.object(main_module, "set_temporary_query_enabled"),
    ):
        committed = asyncio.run(main_module._agent_loop_with_client(messages, client))
    return committed, messages, store, post_tui


def test_tui_simple_shared_loop_view_image_preserves_blocks_and_renders_text(
    tmp_path,
    monkeypatch,
):
    from tools import view_image

    png = tmp_path / "shot.png"
    png_bytes = b"\x89PNG\r\n\x1a\nimage"
    png.write_bytes(png_bytes)
    monkeypatch.setattr(
        "tools.understand_image.safe_path",
        lambda path, tool_name="": Path(path).resolve(),
    )
    monkeypatch.setattr(view_image, "is_understand_image_enabled", lambda: True)
    call = _tool_call(
        "call_v",
        "ViewImage",
        json.dumps({"image_url": str(png)}, ensure_ascii=False),
    )
    committed, messages, store, post_tui = _run_main_loop(
        monkeypatch,
        tmp_path,
        client=_Client(None),
        responses=_responses(call, "seen"),
        message_format="openai_responses",
    )

    assert committed is True
    tool_message = next(message for message in messages if message["role"] == "tool")
    assert tool_message["name"] == "ViewImage"
    assert [block["type"] for block in tool_message["content"]] == ["text", "image"]
    root = store.active_root
    assert root is not None
    assert resolve_image_attachment(root, tool_message["content"][1])[1] == png_bytes
    content_posts = [
        str(call.args[1])
        for call in post_tui.call_args_list
        if len(call.args) > 1 and call.args[0] == main_module.TuiRegion.CONTENT
    ]
    assert any(
        "Loaded 1 image(s) for native inspection: shot.png" in post
        and "[图片：shot.png]" in post
        for post in content_posts
    )


def test_tui_simple_shared_loop_understand_image_attaches_metadata(
    tmp_path,
    monkeypatch,
):
    from tools import understand_image

    png = tmp_path / "red.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nimage")
    monkeypatch.setattr(
        "tools.understand_image.safe_path",
        lambda path, tool_name="": Path(path).resolve(),
    )
    monkeypatch.setattr(
        understand_image,
        "is_understand_image_enabled",
        lambda: True,
    )

    class FakeVisionClient:
        async def generate_stream(self, messages, tools=None):
            yield {
                "type": "done",
                "result": SimpleNamespace(text="红色"),
            }

    async def close_client(client):
        return None

    monkeypatch.setattr(
        understand_image,
        "create_image_understanding_llm_client",
        lambda: FakeVisionClient(),
    )
    monkeypatch.setattr(understand_image, "close_async_llm_client", close_client)
    monkeypatch.setattr(understand_image, "post_tui", lambda *args, **kwargs: None)

    call = _tool_call(
        "call_u",
        "UnderstandImage",
        json.dumps(
            {"prompt": "主色是什么？", "image_url": str(png)},
            ensure_ascii=False,
        ),
    )
    committed, messages, store, post_tui = _run_main_loop(
        monkeypatch,
        tmp_path,
        client=_Client(None),
        responses=_responses(call, "red"),
        message_format="openai_chat",
    )

    assert committed is True
    tool_message = next(message for message in messages if message["role"] == "tool")
    assert tool_message["name"] == "UnderstandImage"
    assert tool_message["content"] == "红色"
    blocks = tool_message["message_metadata"]["understand_image_blocks"]
    assert len(blocks) == 1
    assert blocks[0]["type"] == "image"
    root = store.active_root
    assert root is not None
    assert resolve_image_attachment(root, blocks[0])[1] == png.read_bytes()
    content_posts = [
        str(call.args[1])
        for call in post_tui.call_args_list
        if len(call.args) > 1 and call.args[0] == main_module.TuiRegion.CONTENT
    ]
    assert any("红色" in post for post in content_posts)
